import os
import glob
import joblib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config.default_config import Config
from data.dataset import generate_sensor_points, set_seed
from data.grf_generator import generate_rff_grf
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform


def relative_l2_error(y_pred, y_true, eps=1e-12, denom_tol=1e-6):
    denom = np.linalg.norm(y_true)
    if denom < denom_tol:
        return np.nan
    return np.linalg.norm(y_pred - y_true) / (denom + eps)


def rmse(y_pred, y_true):
    return np.sqrt(np.mean((y_pred - y_true) ** 2))


def sensor_values_to_regular_grid(sensor_points, q_sensor, tol=1e-10):
    """
    将一维 sensor 值恢复为规则二维网格 q_grid(y, x)。
    返回:
        xs: (nx,)
        ys: (ny,)
        q_grid: (ny, nx)
    """
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    xs = np.unique(np.round(sensor_points[:, 0], 12))
    ys = np.unique(np.round(sensor_points[:, 1], 12))

    nx = len(xs)
    ny = len(ys)

    if nx * ny != len(sensor_points):
        raise ValueError(
            "sensor_points are not a pure regular grid. "
            "Please ensure points are generated on a regular mesh."
        )

    q_grid = np.full((ny, nx), np.nan, dtype=np.float64)
    filled = np.zeros((ny, nx), dtype=bool)

    for (x, y), q in zip(sensor_points, q_sensor):
        ix = np.argmin(np.abs(xs - x))
        iy = np.argmin(np.abs(ys - y))

        if abs(xs[ix] - x) > tol or abs(ys[iy] - y) > tol:
            raise ValueError(f"Point ({x}, {y}) is not on recovered regular grid.")

        if filled[iy, ix]:
            raise ValueError(f"Duplicate mapping at grid cell ({iy}, {ix}).")

        q_grid[iy, ix] = q
        filled[iy, ix] = True

    if np.isnan(q_grid).any():
        raise ValueError("Failed to map q_sensor onto a complete regular grid.")

    return xs.astype(np.float64), ys.astype(np.float64), q_grid


def solve_ssss_plate_series_from_regular_load(
    sensor_points,
    q_sensor,
    X_eval,
    Y_eval,
    a,
    b,
    D,
    num_terms=25,
):
    """
    四边简支矩形板在规则网格载荷下的双正弦级数数值积分解。

    控制方程：
        D * ∇⁴w = q

    四边简支边界：
        w = 0

    载荷展开：
        q(x,y) ≈ Σ Q_mn sin(mπx/a) sin(nπy/b)

    对应挠度：
        w_mn = Q_mn / [Dπ⁴((m/a)² + (n/b)²)²]

    注意：
    1. 若 sensor_points 只包含内部点，则积分时自动补充边界点；
    2. 边界处 sin 项为 0，因此补边界时 q 取 0 不影响积分；
    3. num_terms 会根据网格分辨率自动截断，避免高阶模态不稳定。
    """
    xs, ys, q_grid = sensor_values_to_regular_grid(sensor_points, q_sensor)

    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    q_grid = np.asarray(q_grid, dtype=np.float64)

    if q_grid.shape != (len(ys), len(xs)):
        raise ValueError(
            "q_grid shape does not match xs and ys: "
            f"q_grid.shape={q_grid.shape}, len(ys)={len(ys)}, len(xs)={len(xs)}"
        )

    # --------------------------------------------------
    # 1) 补充边界点
    #    如果传感点是内部点，例如 x in (0,a), y in (0,b)，
    #    则 trapz 积分必须补上 0 和 a/b。
    #    由于 sin 在边界为 0，所以 q 边界值取 0 即可。
    # --------------------------------------------------
    tol = 1e-12

    if xs[0] > tol:
        xs = np.concatenate([[0.0], xs])
        q_grid = np.concatenate(
            [np.zeros((q_grid.shape[0], 1), dtype=np.float64), q_grid],
            axis=1,
        )

    if xs[-1] < a - tol:
        xs = np.concatenate([xs, [a]])
        q_grid = np.concatenate(
            [q_grid, np.zeros((q_grid.shape[0], 1), dtype=np.float64)],
            axis=1,
        )

    if ys[0] > tol:
        ys = np.concatenate([[0.0], ys])
        q_grid = np.concatenate(
            [np.zeros((1, q_grid.shape[1]), dtype=np.float64), q_grid],
            axis=0,
        )

    if ys[-1] < b - tol:
        ys = np.concatenate([ys, [b]])
        q_grid = np.concatenate(
            [q_grid, np.zeros((1, q_grid.shape[1]), dtype=np.float64)],
            axis=0,
        )

    # --------------------------------------------------
    # 2) 限制有效模态数
    #    若是 N×N 内部点，补边界后 len(xs)=N+2，
    #    离散正弦展开最多稳定使用 N 阶左右。
    # --------------------------------------------------
    max_terms_x = max(len(xs) - 2, 1)
    max_terms_y = max(len(ys) - 2, 1)

    num_terms_eff = min(num_terms, max_terms_x, max_terms_y)

    if num_terms_eff < num_terms:
        print(
            f"[TruthSolver] num_terms is reduced from {num_terms} "
            f"to {num_terms_eff} according to grid resolution."
        )

    # 兼容新版 numpy
    trapz = getattr(np, "trapezoid", np.trapz)

    w_true = np.zeros_like(X_eval, dtype=np.float64)

    # --------------------------------------------------
    # 3) 双正弦级数积分
    # --------------------------------------------------
    for m in range(1, num_terms_eff + 1):
        sin_m_x_grid = np.sin(m * np.pi * xs / a)          # (nx,)
        sin_m_x_eval = np.sin(m * np.pi * X_eval / a)      # (ny_eval, nx_eval)

        for n in range(1, num_terms_eff + 1):
            sin_n_y_grid = np.sin(n * np.pi * ys / b)      # (ny,)
            sin_n_y_eval = np.sin(n * np.pi * Y_eval / b)  # (ny_eval, nx_eval)

            basis_grid = np.outer(sin_n_y_grid, sin_m_x_grid)  # (ny, nx)

            integrand = q_grid * basis_grid

            integral_x = trapz(integrand, x=xs, axis=1)
            integral_xy = trapz(integral_x, x=ys, axis=0)

            q_mn = 4.0 / (a * b) * integral_xy

            denom = D * np.pi**4 * ((m / a) ** 2 + (n / b) ** 2) ** 2
            w_mn = q_mn / denom

            w_true += w_mn * sin_m_x_eval * sin_n_y_eval

    return w_true.astype(np.float32)

# def predict_field_from_branch(model, u_branch_vec, trunk_input, bc_code):
#     """
#     u_branch_vec: (num_sensors,)
#     trunk_input: (N, 2)
#     bc_code: (4,)
#     """
#     u_branch_tiled = np.repeat(u_branch_vec[None, :], trunk_input.shape[0], axis=0).astype(np.float32)
#     bc_tiled = np.repeat(np.asarray(bc_code, dtype=np.int32)[None, :], trunk_input.shape[0], axis=0)

#     pred = model(
#         [
#             tf.convert_to_tensor(u_branch_tiled, dtype=tf.float32),
#             tf.convert_to_tensor(trunk_input, dtype=tf.float32),
#             tf.convert_to_tensor(bc_tiled, dtype=tf.int32),
#         ],
#         training=False,
#     )

#     n_side = int(np.sqrt(trunk_input.shape[0]))
#     return pred.numpy().reshape(n_side, n_side)

def predict_field_from_branch(model, u_branch_vec, trunk_input, bc_code):
    """
    u_branch_vec: (num_sensors,)
    trunk_input: (N, 2)
    bc_code: (4,)
    """
    import numpy as np
    import tensorflow as tf

    u_branch_tiled = np.repeat(
        np.asarray(u_branch_vec, dtype=np.float32)[None, :],
        trunk_input.shape[0],
        axis=0,
    )

    bc_tiled = np.repeat(
        np.asarray(bc_code, dtype=np.int32)[None, :],
        trunk_input.shape[0],
        axis=0,
    )

    pred = model(
        [
            tf.convert_to_tensor(u_branch_tiled, dtype=tf.float32),
            tf.convert_to_tensor(trunk_input, dtype=tf.float32),
            tf.convert_to_tensor(bc_tiled, dtype=tf.int32),
        ],
        training=False,
    )

    n_side = int(np.sqrt(trunk_input.shape[0]))
    return pred.numpy().reshape(n_side, n_side)

def _fd_weights(x0, x_stencil, derivative_order):
    """
    Finite-difference weights on an arbitrary local stencil.

    Approximate:
        f^(derivative_order)(x0) ≈ sum_j w_j f(x_j)
    """
    x_stencil = np.asarray(x_stencil, dtype=np.float64)
    dx = x_stencil - x0
    n = len(x_stencil)

    A = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        A[k, :] = dx ** k

    rhs = np.zeros(n, dtype=np.float64)
    rhs[derivative_order] = np.math.factorial(derivative_order)

    w = np.linalg.solve(A, rhs)
    return w

def _build_fd_matrix(x, derivative_order, stencil_size=7):
    """
    Build finite-difference differentiation matrix on 1D grid x.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)

    if stencil_size > n:
        stencil_size = n
    if stencil_size <= derivative_order:
        raise ValueError("stencil_size must be larger than derivative_order.")

    Dmat = np.zeros((n, n), dtype=np.float64)
    half = stencil_size // 2

    for i in range(n):
        start = i - half
        start = max(0, start)
        start = min(start, n - stencil_size)
        idx = np.arange(start, start + stencil_size)

        w = _fd_weights(
            x0=x[i],
            x_stencil=x[idx],
            derivative_order=derivative_order,
        )
        Dmat[i, idx] = w

    return Dmat

def _solve_levy_mode_clamped(q_mode, s_grid, beta, D_plate, stencil_size=7):
    """
    Solve one Levy modal ODE with clamped boundary conditions:

        D [W'''' - 2 beta^2 W'' + beta^4 W] = q_mode(s)

    Boundary:
        W(0) = 0, W'(0) = 0,
        W(L) = 0, W'(L) = 0.
    """
    s_grid = np.asarray(s_grid, dtype=np.float64)
    q_mode = np.asarray(q_mode, dtype=np.float64).reshape(-1)

    n = len(s_grid)

    D1 = _build_fd_matrix(s_grid, 1, stencil_size=stencil_size)
    D2 = _build_fd_matrix(s_grid, 2, stencil_size=stencil_size)
    D4 = _build_fd_matrix(s_grid, 4, stencil_size=stencil_size)

    I = np.eye(n, dtype=np.float64)

    A = D_plate * (D4 - 2.0 * beta ** 2 * D2 + beta ** 4 * I)
    rhs = q_mode.copy()

    # clamped boundary at s = 0
    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = 0.0

    A[1, :] = D1[0, :]
    rhs[1] = 0.0

    # clamped boundary at s = L
    A[-2, :] = D1[-1, :]
    rhs[-2] = 0.0

    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    rhs[-1] = 0.0

    W = np.linalg.solve(A, rhs)
    return W.astype(np.float32)


def _regular_grid_from_sensor_points(sensor_points, q_sensor):
    """
    Reconstruct regular-grid q from sensor points.

    Assumes sensor_points are generated by regular tensor grid.
    """
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    x_unique = np.unique(np.round(sensor_points[:, 0], 12))
    y_unique = np.unique(np.round(sensor_points[:, 1], 12))

    nx = len(x_unique)
    ny = len(y_unique)

    if nx * ny != q_sensor.size:
        raise ValueError(
            "sensor_points do not form a regular grid: "
            f"nx*ny={nx*ny}, q_size={q_sensor.size}"
        )

    order = np.lexsort((sensor_points[:, 0], sensor_points[:, 1]))
    q_sorted = q_sensor[order]
    q_grid = q_sorted.reshape(ny, nx)

    return x_unique, y_unique, q_grid


def solve_opposite_ss_plate_by_levy_fd(
    sensor_points,
    q_sensor,
    X_eval,
    Y_eval,
    a,
    b,
    D,
    bc,
    num_terms=31,
    num_ode_points=121,
    stencil_size=7,
):
    """
    Levy-type semi-analytical reference solution for rectangular plates
    with one pair of opposite simply supported edges and the other pair clamped.

    Supported boundary conditions:
        bc = (0, 0, 1, 1): SSCC
             bottom/top simply supported, left/right clamped

        bc = (1, 1, 0, 0): CCSS
             left/right simply supported, bottom/top clamped

    bc order:
        [bottom, top, left, right]

    Governing equation:
        D ∇^4 w = q(x,y)

    Notes:
        - For arbitrary GRF load, this is a Levy-type semi-analytical
          reference solution.
        - The simply supported direction is represented by sine expansion.
        - The other direction is solved as a 1D fourth-order BVP.
    """
    bc = tuple(int(v) for v in bc)

    x_unique, y_unique, q_grid = _regular_grid_from_sensor_points(
        sensor_points=sensor_points,
        q_sensor=q_sensor,
    )

    w_ref = np.zeros_like(X_eval, dtype=np.float64)

    # --------------------------------------------------
    # Case 1: SSCC = bottom/top simply supported
    #         left/right clamped
    #
    # w(x,y) = sum_n W_n(x) sin(n*pi*y/b)
    # --------------------------------------------------
    if bc == (0, 0, 1, 1):
        s_grid = np.linspace(0.0, a, num_ode_points)

        # y integration grid: add boundaries because sin=0 there
        y_full = y_unique.copy()
        q_for_y = q_grid.copy()

        if y_full[0] > 0.0:
            y_full = np.concatenate([[0.0], y_full])
            q_for_y = np.concatenate(
                [np.zeros((1, q_for_y.shape[1])), q_for_y],
                axis=0,
            )

        if y_full[-1] < b:
            y_full = np.concatenate([y_full, [b]])
            q_for_y = np.concatenate(
                [q_for_y, np.zeros((1, q_for_y.shape[1]))],
                axis=0,
            )

        for n in range(1, num_terms + 1):
            beta = n * np.pi / b

            sin_y = np.sin(beta * y_full)[:, None]
            integrand = q_for_y * sin_y

            # q_n(x_i) = 2/b ∫ q(x_i,y) sin(nπy/b) dy
            qn_on_x = (2.0 / b) * np.trapz(integrand, y_full, axis=0)

            # interpolate q_n(x) onto ODE grid including x=0,a
            qn_s = np.interp(
                s_grid,
                x_unique,
                qn_on_x,
                left=qn_on_x[0],
                right=qn_on_x[-1],
            )

            Wn = _solve_levy_mode_clamped(
                q_mode=qn_s,
                s_grid=s_grid,
                beta=beta,
                D_plate=D,
                stencil_size=stencil_size,
            )

            Wn_eval = np.interp(
                X_eval.ravel(),
                s_grid,
                Wn,
            ).reshape(X_eval.shape)

            w_ref += Wn_eval * np.sin(beta * Y_eval)

        return w_ref.astype(np.float32)

    # --------------------------------------------------
    # Case 2: CCSS = left/right simply supported
    #         bottom/top clamped
    #
    # w(x,y) = sum_m W_m(y) sin(m*pi*x/a)
    # --------------------------------------------------
    elif bc == (1, 1, 0, 0):
        s_grid = np.linspace(0.0, b, num_ode_points)

        # x integration grid: add boundaries because sin=0 there
        x_full = x_unique.copy()
        q_for_x = q_grid.copy()

        if x_full[0] > 0.0:
            x_full = np.concatenate([[0.0], x_full])
            q_for_x = np.concatenate(
                [np.zeros((q_for_x.shape[0], 1)), q_for_x],
                axis=1,
            )

        if x_full[-1] < a:
            x_full = np.concatenate([x_full, [a]])
            q_for_x = np.concatenate(
                [q_for_x, np.zeros((q_for_x.shape[0], 1))],
                axis=1,
            )

        for m in range(1, num_terms + 1):
            alpha = m * np.pi / a

            sin_x = np.sin(alpha * x_full)[None, :]
            integrand = q_for_x * sin_x

            # q_m(y_j) = 2/a ∫ q(x,y_j) sin(mπx/a) dx
            qm_on_y = (2.0 / a) * np.trapz(integrand, x_full, axis=1)

            # interpolate q_m(y) onto ODE grid including y=0,b
            qm_s = np.interp(
                s_grid,
                y_unique,
                qm_on_y,
                left=qm_on_y[0],
                right=qm_on_y[-1],
            )

            Wm = _solve_levy_mode_clamped(
                q_mode=qm_s,
                s_grid=s_grid,
                beta=alpha,
                D_plate=D,
                stencil_size=stencil_size,
            )

            Wm_eval = np.interp(
                Y_eval.ravel(),
                s_grid,
                Wm,
            ).reshape(Y_eval.shape)

            w_ref += Wm_eval * np.sin(alpha * X_eval)

        return w_ref.astype(np.float32)

    else:
        raise ValueError(
            "Unsupported bc for Levy-type opposite-edge simply supported solution. "
            f"Got bc={bc}. Supported: (0,0,1,1) and (1,1,0,0)."
        )
