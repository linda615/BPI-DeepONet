import tensorflow as tf
from data.dataset import prepare_model_input
import numpy as np

def apply_boundary_output_transform(u_pred, bc, x, a=1.0, b=1.0):
    """
    Hard output transform for essential BCs.

    bc edge order: [bottom, top, left, right]
    0 = simply supported: enforce w = 0
    1 = clamped: enforce w = 0 and dw/dn = 0
    2 = free: no hard displacement constraint
    """
    x_coord = x[:, 0:1]
    y_coord = x[:, 1:2]

    bottom = bc[:, 0:1]
    top = bc[:, 1:2]
    left = bc[:, 2:3]
    right = bc[:, 3:4]

    d_bottom = y_coord / b
    d_top = (b - y_coord) / b
    d_left = x_coord / a
    d_right = (a - x_coord) / a

    def edge_factor(edge, d):
        edge = tf.cast(edge, tf.int32)

        is_ss = tf.cast(tf.equal(edge, 0), tf.float32)
        is_cl = tf.cast(tf.equal(edge, 1), tf.float32)
        is_fr = tf.cast(tf.equal(edge, 2), tf.float32)

        return (
            is_ss * d
            + is_cl * tf.square(d)
            + is_fr * tf.ones_like(d)
        )

    u_final = (
        u_pred
        * edge_factor(bottom, d_bottom)
        * edge_factor(top, d_top)
        * edge_factor(left, d_left)
        * edge_factor(right, d_right)
    )

    return u_final



def compute_plate_quantities(model, u_tiled, x_tiled, bc_tiled, training=False):
    with tf.GradientTape(persistent=True) as tape4:
        tape4.watch(x_tiled)
        with tf.GradientTape(persistent=True) as tape3:
            tape3.watch(x_tiled)
            with tf.GradientTape(persistent=True) as tape2:
                tape2.watch(x_tiled)
                with tf.GradientTape() as tape1:
                    tape1.watch(x_tiled)
                    w = model([u_tiled, x_tiled, bc_tiled], training=training)

                dw = tape1.gradient(w, x_tiled)
                dw_dx = dw[:, 0:1]
                dw_dy = dw[:, 1:2]

            d2w_from_dx = tape2.gradient(dw_dx, x_tiled)
            d2w_from_dy = tape2.gradient(dw_dy, x_tiled)

            d2w_dx2 = d2w_from_dx[:, 0:1]
            d2w_dxdy = d2w_from_dx[:, 1:2]
            d2w_dydx = d2w_from_dy[:, 0:1]
            d2w_dy2 = d2w_from_dy[:, 1:2]

        d3w_from_dx2 = tape3.gradient(d2w_dx2, x_tiled)
        d3w_from_dy2 = tape3.gradient(d2w_dy2, x_tiled)

        d3w_dx3 = d3w_from_dx2[:, 0:1]
        d3w_dx2dy = d3w_from_dx2[:, 1:2]

        d3w_dxdy2 = d3w_from_dy2[:, 0:1]
        d3w_dy3 = d3w_from_dy2[:, 1:2]

    d4w_dx4 = tape4.gradient(d3w_dx3, x_tiled)[:, 0:1]
    d4w_dy4 = tape4.gradient(d3w_dy3, x_tiled)[:, 1:2]

    d4w_dx2dy2_a = tape4.gradient(d3w_dx2dy, x_tiled)[:, 1:2]
    d4w_dx2dy2_b = tape4.gradient(d3w_dxdy2, x_tiled)[:, 0:1]
    d4w_dx2dy2 = 0.5 * (d4w_dx2dy2_a + d4w_dx2dy2_b)

    del tape1, tape2, tape3, tape4

    return {
        "w": w,
        "dw_dx": dw_dx,
        "dw_dy": dw_dy,
        "d2w_dx2": d2w_dx2,
        "d2w_dxdy": d2w_dxdy,
        "d2w_dydx": d2w_dydx,
        "d2w_dy2": d2w_dy2,
        "d3w_dx3": d3w_dx3,
        "d3w_dx2dy": d3w_dx2dy,
        "d3w_dxdy2": d3w_dxdy2,
        "d3w_dy3": d3w_dy3,
        "d4w_dx4": d4w_dx4,
        "d4w_dx2dy2": d4w_dx2dy2,
        "d4w_dy4": d4w_dy4,
    }


def masked_mse(values, mask):
    """
    Safe masked mean square error.
    Returns 0 if the mask selects no elements.
    """
    mask = tf.cast(mask, tf.bool)

    def true_fn():
        selected = tf.boolean_mask(values, mask)
        return tf.reduce_mean(tf.square(selected))

    def false_fn():
        return tf.constant(0.0, dtype=tf.float32)

    return tf.cond(tf.reduce_any(mask), true_fn, false_fn)


def make_loss_scales(D, a, b, q_scale=1.0, eps=1e-8):
    """
    Fixed physical scales for nondimensionalizing residual losses.

    The boundary residuals in this code use derivatives of w rather than
    D-multiplied bending moments/shear forces, so their natural scales are
    derived from w_scale = q_scale * L^4 / D.
    """
    eps_tf = tf.constant(eps, dtype=tf.float32)

    D_tf = tf.maximum(tf.abs(tf.cast(D, tf.float32)), eps_tf)
    a_tf = tf.abs(tf.cast(a, tf.float32))
    b_tf = tf.abs(tf.cast(b, tf.float32))
    L_tf = tf.maximum(tf.maximum(a_tf, b_tf), eps_tf)
    q_tf = tf.maximum(tf.abs(tf.cast(q_scale, tf.float32)), eps_tf)

    w_scale = q_tf * L_tf ** 4 / D_tf

    return {
        "pde": q_tf,
        "w": w_scale,
        "slope": w_scale / L_tf,
        "curvature": w_scale / (L_tf ** 2),
        "third_derivative": w_scale / (L_tf ** 3),
    }


def scale_residual(values, scales, key):
    if scales is None:
        return values
    return values / scales[key]


def compute_bc_loss(fields, x_tiled, bc_tiled, a, b, nu, hard_bc=False, eps=1e-4, scales=None):
    w = fields["w"]
    dw_dx = fields["dw_dx"]
    dw_dy = fields["dw_dy"]
    d2w_dx2 = fields["d2w_dx2"]
    d2w_dy2 = fields["d2w_dy2"]
    d3w_dx3 = fields["d3w_dx3"]
    d3w_dx2dy = fields["d3w_dx2dy"]
    d3w_dxdy2 = fields["d3w_dxdy2"]
    d3w_dy3 = fields["d3w_dy3"]

    bc_loss = tf.constant(0.0, dtype=tf.float32)

    bottom = x_tiled[:, 1] < eps
    top = x_tiled[:, 1] > b - eps
    left = x_tiled[:, 0] < eps
    right = x_tiled[:, 0] > a - eps
    edge_masks = [bottom, top, left, right]

    for edge_idx, edge_mask in enumerate(edge_masks):
        edge_type = bc_tiled[:, edge_idx]

        # simply supported: 0
        mask_ss = tf.logical_and(edge_mask, tf.equal(edge_type, 0))
        if edge_idx in [0, 1]:
            M_ss = d2w_dy2 + nu * d2w_dx2
        else:
            M_ss = d2w_dx2 + nu * d2w_dy2

        if hard_bc:
            bc_loss += masked_mse(scale_residual(M_ss, scales, "curvature"), mask_ss)
        else:
            bc_loss += (
                masked_mse(scale_residual(w, scales, "w"), mask_ss)
                + masked_mse(scale_residual(M_ss, scales, "curvature"), mask_ss)
            )

        # clamped: 1
        mask_clamped = tf.logical_and(edge_mask, tf.equal(edge_type, 1))
        if not hard_bc:
            if edge_idx in [0, 1]:
                dw_n = dw_dy
            else:
                dw_n = dw_dx
            bc_loss += (
                masked_mse(scale_residual(w, scales, "w"), mask_clamped)
                + masked_mse(scale_residual(dw_n, scales, "slope"), mask_clamped)
            )

        # free: 2
        mask_free = tf.logical_and(edge_mask, tf.equal(edge_type, 2))
        if edge_idx in [0, 1]:
            M_free = d2w_dy2 + nu * d2w_dx2
            Q_free = d3w_dy3 + (2.0 - nu) * d3w_dx2dy
        else:
            M_free = d2w_dx2 + nu * d2w_dy2
            Q_free = d3w_dx3 + (2.0 - nu) * d3w_dxdy2

        bc_loss += (
            masked_mse(scale_residual(M_free, scales, "curvature"), mask_free)
            + masked_mse(scale_residual(Q_free, scales, "third_derivative"), mask_free)
        )

    return bc_loss

def compute_modal_loss(
    fields,
    q_tiled,
    x_tiled,
    a,
    b,
    D,
    num_points_per_sample,
    modes=((1, 1),),
    relative=True,
    eps=1e-8,
):
    """
    Modal amplitude loss for SSSS Kirchhoff plate.

    For SSSS plate:
        D * ∇⁴w = q

    Sine modal relation:
        W_mn = Q_mn / [D*pi^4*((m/a)^2 + (n/b)^2)^2]

    This loss constrains the predicted displacement modal coefficient W_mn
    to match the coefficient implied by the physical load q.

    Parameters
    ----------
    fields:
        dictionary containing fields["w"], shape (B*Np, 1)
    q_tiled:
        physical load q, shape (B*Np, 1) or (B*Np,)
        注意：这里必须使用 q_raw 对应的物理载荷，不要用归一化后的 u_branch。
    x_tiled:
        coordinates, shape (B*Np, 2)
    a, b, D:
        plate size and bending stiffness
    num_points_per_sample:
        Np, usually cfg.num_points_per_axis ** 2
    modes:
        sine modes to constrain. Start with ((1, 1),)
    relative:
        if True, use relative modal coefficient error
    eps:
        numerical stability

    Returns
    -------
    modal_loss: tf.Tensor scalar
    """

    w = fields["w"]

    w = tf.reshape(tf.cast(w, tf.float32), [-1])
    q_tiled = tf.reshape(tf.cast(q_tiled, tf.float32), [-1])
    x_tiled = tf.cast(x_tiled, tf.float32)

    num_points_per_sample = tf.cast(num_points_per_sample, tf.int32)

    total_points = tf.shape(w)[0]
    batch_size = total_points // num_points_per_sample

    # reshape to (B, Np)
    w_bn = tf.reshape(w, [batch_size, num_points_per_sample])
    q_bn = tf.reshape(q_tiled, [batch_size, num_points_per_sample])

    x_bn = tf.reshape(x_tiled[:, 0], [batch_size, num_points_per_sample])
    y_bn = tf.reshape(x_tiled[:, 1], [batch_size, num_points_per_sample])

    a_tf = tf.cast(a, tf.float32)
    b_tf = tf.cast(b, tf.float32)
    D_tf = tf.cast(D, tf.float32)
    pi_tf = tf.constant(np.pi, dtype=tf.float32)

    modal_losses = []

    for m, n in modes:
        m_tf = tf.cast(m, tf.float32)
        n_tf = tf.cast(n, tf.float32)

        basis = (
            tf.sin(m_tf * pi_tf * x_bn / a_tf)
            * tf.sin(n_tf * pi_tf * y_bn / b_tf)
        )

        # For uniformly distributed interior points:
        # Q_mn = 4/(ab) ∫∫ q phi dxdy ≈ 4 * mean(q * phi)
        Q_mn = 4.0 * tf.reduce_mean(q_bn * basis, axis=1)

        denom = (
            D_tf
            * pi_tf ** 4
            * ((m_tf / a_tf) ** 2 + (n_tf / b_tf) ** 2) ** 2
        )

        W_ref = Q_mn / denom

        # Predicted modal coefficient:
        # W_mn = 4/(ab) ∫∫ w phi dxdy ≈ 4 * mean(w * phi)
        W_pred = 4.0 * tf.reduce_mean(w_bn * basis, axis=1)

        if relative:
            loss_mn = tf.reduce_mean(
                tf.square((W_pred - W_ref) / (tf.abs(W_ref) + eps))
            )
        else:
            loss_mn = tf.reduce_mean(tf.square(W_pred - W_ref))

        modal_losses.append(loss_mn)

    modal_loss = tf.add_n(modal_losses) / float(len(modes))

    return modal_loss

def tile_branch_and_bc(u_branch_batch, x_points, bc_batch):
    """
    将 branch 输入和边界编码展开到给定空间点。
    不需要 q，用于 BC loss。
    """
    num_samples = tf.shape(u_branch_batch)[0]
    num_points = tf.shape(x_points)[0]

    u_tiled = tf.repeat(
        u_branch_batch,
        repeats=num_points,
        axis=0,
    )

    x_tiled = tf.tile(
        x_points,
        [num_samples, 1],
    )

    bc_tiled = tf.repeat(
        bc_batch,
        repeats=num_points,
        axis=0,
    )

    return (
        tf.cast(u_tiled, tf.float32),
        tf.cast(x_tiled, tf.float32),
        tf.cast(bc_tiled, tf.int32),
    )


def compute_sine_coeff_from_grid(Z, X, Y, a, b, m=1, n=1):
    basis = np.sin(m * np.pi * X / a) * np.sin(n * np.pi * Y / b)
    integrand = Z * basis

    x = X[0, :]
    y = Y[:, 0]

    integral_x = np.trapz(integrand, x=x, axis=1)
    integral_xy = np.trapz(integral_x, x=y)

    coeff = 4.0 / (a * b) * integral_xy
    return coeff

def compute_w11_from_q(sensor_points, q_sensor, a, b, D):
    x_unique = np.unique(np.round(sensor_points[:, 0], 12))
    y_unique = np.unique(np.round(sensor_points[:, 1], 12))

    order = np.lexsort((sensor_points[:, 0], sensor_points[:, 1]))
    q_grid = q_sensor[order].reshape(len(y_unique), len(x_unique))

    Xq, Yq = np.meshgrid(x_unique, y_unique)

    Q11 = compute_sine_coeff_from_grid(q_grid, Xq, Yq, a, b, m=1, n=1)

    denom = D * np.pi**4 * ((1.0 / a) ** 2 + (1.0 / b) ** 2) ** 2
    W11 = Q11 / denom

    return W11


def compute_total_loss(
    model,
    data_tuple,
    D,
    nu,
    a,
    b,
    num_points_per_axis,
    lambda_pde=1.0,
    lambda_bc=1.0,
    lambda_modal=0.1,
    hard_bc=False,
    normalize_loss=False,
    loss_q_scale=1.0,
    loss_scale_eps=1e-8,
    training=False,
):
    # 5 个输入：Branch输入、PDE点上的q、边界编码、内部PDE点、边界点
    u_branch_batch, q_raw_batch, bc_batch, x_pde, x_bc = data_tuple

    loss_scales = None
    if normalize_loss:
        loss_scales = make_loss_scales(
            D=D,
            a=a,
            b=b,
            q_scale=loss_q_scale,
            eps=loss_scale_eps,
        )

    # ==================================================
    # 1) PDE loss：只在内部点 x_pde 上计算
    # ==================================================
    u_pde_tiled, q_pde_tiled, x_pde_tiled, bc_pde_tiled = prepare_model_input(
        u_branch_batch,
        q_raw_batch,
        x_pde,
        bc_batch,
    )

    u_pde_tiled = tf.cast(u_pde_tiled, tf.float32)
    q_pde_tiled = tf.cast(q_pde_tiled, tf.float32)
    x_pde_tiled = tf.cast(x_pde_tiled, tf.float32)
    bc_pde_tiled = tf.cast(bc_pde_tiled, tf.int32)

    fields_pde = compute_plate_quantities(
        model=model,
        u_tiled=u_pde_tiled,
        x_tiled=x_pde_tiled,
        bc_tiled=bc_pde_tiled,
        training=training,
    )

    pde_residual = D * (
        fields_pde["d4w_dx4"]
        + 2.0 * fields_pde["d4w_dx2dy2"]
        + fields_pde["d4w_dy4"]
    ) - q_pde_tiled

    pde_residual_for_loss = scale_residual(pde_residual, loss_scales, "pde")
    pde_loss = tf.reduce_mean(tf.square(pde_residual_for_loss))

    # ==================================================
    # 2) BC loss：只在边界点 x_bc 上计算
    # ==================================================
    u_bc_tiled, x_bc_tiled, bc_bc_tiled = tile_branch_and_bc(
        u_branch_batch=u_branch_batch,
        x_points=x_bc,
        bc_batch=bc_batch,
    )

    fields_bc = compute_plate_quantities(
        model=model,
        u_tiled=u_bc_tiled,
        x_tiled=x_bc_tiled,
        bc_tiled=bc_bc_tiled,
        training=training,
    )

    bc_loss = compute_bc_loss(
        fields=fields_bc,
        x_tiled=x_bc_tiled,
        bc_tiled=bc_bc_tiled,
        a=a,
        b=b,
        nu=nu,
        hard_bc=hard_bc,
        scales=loss_scales,
    )
    #
    if lambda_modal > 0:
        modal_loss = compute_modal_loss(
            fields=fields_pde,
            q_tiled=q_pde_tiled,
            x_tiled=x_pde_tiled,
            a=a,
            b=b,
            D=D,
            num_points_per_sample= num_points_per_axis ** 2,
            modes=((1, 1), (1, 2), (2, 1), (2, 2)),
            relative=True,
        )
    else:
        modal_loss = tf.constant(0.0, dtype=tf.float32)
        
    total_loss = lambda_pde * pde_loss + lambda_bc * bc_loss + lambda_modal * modal_loss

    return total_loss, pde_loss, bc_loss, modal_loss
