import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config.default_config import Config
from data.dataset import generate_interior_points, set_seed
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform


# D:/Program/Anaconda/envs/TF2.x/python.exe -m experiments.evaluate_saved_grf_multi_sample_SSSS


def relative_l2_error(y_pred, y_true):
    return np.linalg.norm(y_pred - y_true) / (np.linalg.norm(y_true) + 1e-8)


def build_model(cfg, num_sensors):
    """
    Rebuild the same model structure as used in training.
    IMPORTANT:
    The architecture here must match the training configuration exactly.
    """
    output_transform = apply_boundary_output_transform if cfg.use_output_transform else None

    model = DeepONetBoundary(
        branch_input_dim=num_sensors,
        trunk_input_dim=cfg.trunk_input_dim,
        branch_hidden=cfg.branch_hidden,
        trunk_hidden=cfg.trunk_hidden,
        emb_dim=cfg.emb_dim,
        bc_layers=cfg.bc_layers,
        mix_layers=cfg.mix_layers,
        use_bem=True,
        use_mixing=cfg.use_mixing,
        output_transform=output_transform,
    )

    dummy_u = tf.zeros((1, num_sensors), dtype=tf.float32)
    dummy_x = tf.zeros((1, 2), dtype=tf.float32)
    dummy_bc = tf.zeros((1, 4), dtype=tf.int32)
    _ = model([dummy_u, dummy_x, dummy_bc], training=False)

    return model


def make_branch_input(load_values_on_sensors, num_query_points):
    """
    load_values_on_sensors: shape (num_sensors,)
    return: shape (num_query_points, num_sensors)
    """
    return np.repeat(load_values_on_sensors[None, :], num_query_points, axis=0).astype(np.float32)


def solve_ssss_plate_by_sine_lstsq(
    sensor_points,
    q_sensor,
    X_eval,
    Y_eval,
    a,
    b,
    D,
    num_terms=50,
):
    """
    Four-edge simply supported plate reference solution for a general load.

    q(x,y) is first approximated by a sine-series expansion:
        q(x,y) ≈ sum Q_mn sin(m*pi*x/a) sin(n*pi*y/b)

    For SSSS Kirchhoff plate:
        w_mn = Q_mn / [D*pi^4*((m/a)^2 + (n/b)^2)^2]

    For GRF-based loads, this is a sine-series reference solution rather than
    a closed-form analytical solution.
    """
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    x = sensor_points[:, 0]
    y = sensor_points[:, 1]

    basis_cols = []
    modes = []

    for m_ in range(1, num_terms + 1):
        for n_ in range(1, num_terms + 1):
            phi = (
                np.sin(m_ * np.pi * x / a)
                * np.sin(n_ * np.pi * y / b)
            )
            basis_cols.append(phi)
            modes.append((m_, n_))

    A = np.stack(basis_cols, axis=1)
    coeffs, *_ = np.linalg.lstsq(A, q_sensor, rcond=None)

    w_ref = np.zeros_like(X_eval, dtype=np.float64)

    for coef, (m_, n_) in zip(coeffs, modes):
        denom = D * np.pi ** 4 * ((m_ / a) ** 2 + (n_ / b) ** 2) ** 2
        w_coef = coef / denom

        w_ref += (
            w_coef
            * np.sin(m_ * np.pi * X_eval / a)
            * np.sin(n_ * np.pi * Y_eval / b)
        )

    return w_ref.astype(np.float32)


def solve_ssss_plate_by_sine_projection_regular(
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
    Stable SSSS Kirchhoff plate reference solution for regular-grid load samples.

    q(x,y) is projected onto sine basis by numerical integration:
        Q_mn = 4/(ab) ∫∫ q(x,y) sin(mπx/a) sin(nπy/b) dxdy

    For SSSS plate:
        w_mn = Q_mn / [Dπ^4((m/a)^2 + (n/b)^2)^2]
    """
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    x_unique = np.unique(np.round(sensor_points[:, 0], 12))
    y_unique = np.unique(np.round(sensor_points[:, 1], 12))

    nx = len(x_unique)
    ny = len(y_unique)

    if nx * ny != q_sensor.size:
        raise ValueError(
            "sensor_points do not form a regular tensor grid, "
            f"nx*ny={nx*ny}, q_size={q_sensor.size}"
        )

    # 按 y 再按 x 排序，保证 q_grid 与 meshgrid(x_unique, y_unique) 对应
    order = np.lexsort((sensor_points[:, 0], sensor_points[:, 1]))
    q_sorted = q_sensor[order]
    q_grid = q_sorted.reshape(ny, nx)

    # 模态数不能远大于网格分辨率，否则会产生混叠和不稳定
    max_terms = min(nx - 1, ny - 1)
    num_terms = min(num_terms, max_terms)

    # 如果传感点不含边界，积分时补上边界。由于 sin 在边界为 0，边界 integrand 为 0。
    x_full = x_unique.copy()
    y_full = y_unique.copy()
    q_full = q_grid.copy()

    if x_full[0] > 0.0:
        x_full = np.concatenate([[0.0], x_full])
        q_full = np.concatenate([np.zeros((q_full.shape[0], 1)), q_full], axis=1)

    if x_full[-1] < a:
        x_full = np.concatenate([x_full, [a]])
        q_full = np.concatenate([q_full, np.zeros((q_full.shape[0], 1))], axis=1)

    if y_full[0] > 0.0:
        y_full = np.concatenate([[0.0], y_full])
        q_full = np.concatenate([np.zeros((1, q_full.shape[1])), q_full], axis=0)

    if y_full[-1] < b:
        y_full = np.concatenate([y_full, [b]])
        q_full = np.concatenate([q_full, np.zeros((1, q_full.shape[1]))], axis=0)

    Xs, Ys = np.meshgrid(x_full, y_full)

    w_ref = np.zeros_like(X_eval, dtype=np.float64)

    for m_ in range(1, num_terms + 1):
        for n_ in range(1, num_terms + 1):
            basis_sensor = (
                np.sin(m_ * np.pi * Xs / a)
                * np.sin(n_ * np.pi * Ys / b)
            )

            integrand = q_full * basis_sensor

            # 先对 x 积分，再对 y 积分
            integral_x = np.trapz(integrand, x_full, axis=1)
            integral_xy = np.trapz(integral_x, y_full)

            Q_mn = 4.0 / (a * b) * integral_xy

            denom = D * np.pi ** 4 * ((m_ / a) ** 2 + (n_ / b) ** 2) ** 2
            w_mn = Q_mn / denom

            w_ref += (
                w_mn
                * np.sin(m_ * np.pi * X_eval / a)
                * np.sin(n_ * np.pi * Y_eval / b)
            )

    print(f"Use sine projection reference solution with num_terms={num_terms}")

    return w_ref.astype(np.float32)

def plot_results(X_grid, Y_grid, w_true, w_pred, title_prefix, save_path=None):
    """
    Plot reference solution, prediction, and absolute error.
    """
    abs_err = np.abs(w_true - w_pred)

    vmin = min(np.min(w_true), np.min(w_pred))
    vmax = max(np.max(w_true), np.max(w_pred))

    fig, axs = plt.subplots(1, 3, figsize=(16, 5))

    c1 = axs[0].contourf(
        X_grid,
        Y_grid,
        w_true,
        levels=50,
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )
    axs[0].set_title(f"{title_prefix} - Reference Solution")
    plt.colorbar(c1, ax=axs[0])

    c2 = axs[1].contourf(
        X_grid,
        Y_grid,
        w_pred,
        levels=50,
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )
    axs[1].set_title(f"{title_prefix} - BPI-DeepONet prediction")
    plt.colorbar(c2, ax=axs[1])

    c3 = axs[2].contourf(
        X_grid,
        Y_grid,
        abs_err,
        levels=50,
        cmap="hot",
    )
    axs[2].set_title(f"{title_prefix} - Absolute Error")
    plt.colorbar(c3, ax=axs[2])

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    plt.show()


def plot_load_field(sensor_points, q_sensor, cfg, save_path=None):
    """
    Plot the saved physical load q on the branch sensor points.
    """
    n = cfg.num_points_per_axis

    if q_sensor.shape[0] == n * n:
        q_grid = q_sensor.reshape(n, n)

        fig, ax = plt.subplots(1, 1, figsize=(5, 4))
        c = ax.contourf(q_grid, levels=40, cmap="jet")
        ax.set_title("Saved background-GRF load on branch sensor points")
        plt.colorbar(c, ax=ax)
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)

        plt.show()
    else:
        print(
            "Skip load contour plot because q_sensor cannot be reshaped to "
            f"({n}, {n}). q_sensor.shape={q_sensor.shape}"
        )


def load_branch_input_for_background_grf(save_dir, split, sample_index, q_sensor, cfg):
    """
    Build Branch input using the new normalization:

        u_branch = (q - q0) / (q0 * alpha)

    If saved u_{split}_branch.npy exists, load it directly.
    This is the safest option because it exactly matches training.
    """
    u_branch_path = os.path.join(save_dir, f"u_{split}_branch.npy")

    if os.path.exists(u_branch_path):
        u_all = np.load(u_branch_path)
        u_sensor = u_all[sample_index].astype(np.float32)
        print("Loaded saved normalized branch input:", u_branch_path)
        return u_sensor

    q0_bg = getattr(cfg, "background_q0", 1.0)
    alpha_grf = getattr(cfg, "background_alpha", 0.2)

    if abs(q0_bg * alpha_grf) < 1e-12:
        raise ValueError(
            "Invalid background GRF normalization: q0 * alpha is too small."
        )

    u_sensor = ((q_sensor - q0_bg) / (q0_bg * alpha_grf)).astype(np.float32)

    print("Use fixed background-GRF normalization:")
    print("  u_branch = (q - q0) / (q0 * alpha)")
    print(f"  q0 = {q0_bg}")
    print(f"  alpha = {alpha_grf}")

    return u_sensor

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


def evaluate_one_sample(
    model,
    cfg,
    sensor_points,
    X_grid,
    Y_grid,
    trunk_input,
    trunk_tensor,
    q_raw,
    u_all,
    ls,
    split,
    sample_index,
    test_dir,
    plot=False,
):
    """
    Evaluate one saved GRF sample.
    """

    q_sensor = q_raw[sample_index].astype(np.float32)

    if u_all is not None:
        u_sensor = u_all[sample_index].astype(np.float32)
    else:
        q0_bg = getattr(cfg, "background_q0", 1.0)
        u_sensor = (q_sensor / q0_bg).astype(np.float32)

    if ls is not None:
        ell = float(ls[sample_index])
    else:
        ell = np.nan

    # Reference solution
    w_true = solve_ssss_plate_by_sine_projection_regular(
        sensor_points=sensor_points,
        q_sensor=q_sensor,
        X_eval=X_grid,
        Y_eval=Y_grid,
        a=cfg.a,
        b=cfg.b,
        D=cfg.D,
        num_terms=getattr(cfg, "truth_val_num_terms", 25),
    )

    # Branch input
    branch_input = make_branch_input(
        load_values_on_sensors=u_sensor,
        num_query_points=trunk_input.shape[0],
    )

    bc = tf.constant([[0, 0, 0, 0]] * trunk_input.shape[0], dtype=tf.int32)

    pred = model(
        [
            tf.convert_to_tensor(branch_input, dtype=tf.float32),
            trunk_tensor,
            bc,
        ],
        training=False,
    )

    m = X_grid.shape[0]
    w_pred = pred.numpy().reshape(m, m)
    
    
    W11_true = compute_w11_from_q(sensor_points, q_sensor, cfg.a, cfg.b, cfg.D)

    W11_pred = compute_sine_coeff_from_grid(
        w_pred,
        X_grid,
        Y_grid,
        cfg.a,
        cfg.b,
        m=1,
        n=1,
    )

    scale = W11_true / (W11_pred + 1e-12)

    w_pred_scaled = scale * w_pred

    rel_l2_scaled = relative_l2_error(w_pred_scaled, w_true)

    
    # print("w_true min:", np.min(w_true))
    # print("w_true max:", np.max(w_true))
    # print("w_pred min:", np.min(w_pred))
    # print("w_pred max:", np.max(w_pred))
    # print("abs_err max:", np.max(np.abs(w_true - w_pred)))
    plot_results(
        X_grid=X_grid,
        Y_grid=Y_grid,
        w_true=w_true,
        w_pred=w_pred,
        title_prefix="Background-GRF load",
        save_path=os.path.join(test_dir, "background_grf_reference_prediction_error.pdf"),
    ) 
    # Metrics
    rel_l2 = relative_l2_error(w_pred, w_true)
    
    
    # print("W11_true =", W11_true)
    # print("W11_pred =", W11_pred)
    # print("scale =", scale)
    # print("rel_l2 before =", rel_l2)
    # print("rel_l2 after modal scaling =", rel_l2_scaled)
    
    rmse_value = np.sqrt(np.mean((w_pred - w_true) ** 2))

    true_peak = np.max(np.abs(w_true))
    pred_peak = np.max(np.abs(w_pred))
    peak_ratio = pred_peak / (true_peak + 1e-12)

    true_norm = np.linalg.norm(w_true.ravel())
    pred_norm = np.linalg.norm(w_pred.ravel())
    norm_ratio = pred_norm / (true_norm + 1e-12)

    true_rms = np.sqrt(np.mean(w_true ** 2))
    pred_rms = np.sqrt(np.mean(w_pred ** 2))

    dot = np.sum(w_pred.ravel() * w_true.ravel())
    correlation = dot / (true_norm * pred_norm + 1e-12)

    result = {
        "split": split,
        "sample_index": sample_index,
        "ell": ell,
        "rel_l2": rel_l2,
        "rmse": rmse_value,
        "true_peak": true_peak,
        "pred_peak": pred_peak,
        "peak_ratio": peak_ratio,
        "true_norm": true_norm,
        "pred_norm": pred_norm,
        "norm_ratio": norm_ratio,
        "true_rms": true_rms,
        "pred_rms": pred_rms,
        "correlation": correlation,
        "pred_min": np.min(w_pred),
        "pred_max": np.max(w_pred),
        "true_min": np.min(w_true),
        "true_max": np.max(w_true),
    }

    print(
        f"[{split} sample {sample_index:04d}] "
        f"l={ell:.2f} | "
        f"relL2={rel_l2:.6e} | "
        f"RMSE={rmse_value:.6e} | "
        f"peak_ratio={peak_ratio:.6e} | "
        f"norm_ratio={norm_ratio:.6e} | "
        f"corr={correlation:.6e}"
    )

    if plot:
        sample_dir = os.path.join(test_dir, f"sample_{sample_index:04d}")
        os.makedirs(sample_dir, exist_ok=True)

        np.save(os.path.join(sample_dir, "w_true.npy"), w_true)
        np.save(os.path.join(sample_dir, "w_pred.npy"), w_pred)
        np.save(os.path.join(sample_dir, "abs_error.npy"), np.abs(w_true - w_pred))
        np.save(os.path.join(sample_dir, "q_sensor.npy"), q_sensor)
        np.save(os.path.join(sample_dir, "u_sensor.npy"), u_sensor)

        if np.isnan(ell):
            title_prefix = f"Background-GRF load, sample={sample_index}"
        else:
            title_prefix = f"Background-GRF load, sample={sample_index}, l={ell:.2f}"

        plot_results(
            X_grid=X_grid,
            Y_grid=Y_grid,
            w_true=w_true,
            w_pred=w_pred,
            title_prefix=title_prefix,
            save_path=os.path.join(sample_dir, "reference_prediction_error.pdf"),
        )

    return result




def main():
    cfg = Config()
    set_seed(cfg.seed)

    # =========================
    # 0. paths
    # =========================
    save_dir = cfg.save_dir

    # 可改为 "train" / "val" / "test"
    split = "val"

    # 多样本验证数量
    num_eval_samples = 10

    # 是否保存每个样本的图
    # 建议先 False，只保存统计结果；需要论文图时再设 True
    plot_each_sample = False

    test_dir = os.path.join(save_dir, f"multi_sample_eval_{split}")
    os.makedirs(test_dir, exist_ok=True)

    weight_path = os.path.join(save_dir, "best_val_weights")

    q_path = os.path.join(save_dir, f"q_{split}_raw.npy")
    ls_path = os.path.join(save_dir, f"ls_{split}.npy")
    u_branch_path = os.path.join(save_dir, f"u_{split}_branch.npy")
    saved_sensor_path = os.path.join(save_dir, "branch_sensor_points.npy")

    # =========================
    # 1. load saved data
    # =========================
    if not os.path.exists(q_path):
        raise FileNotFoundError(
            f"Cannot find {q_path}. Please save q_{split}_raw.npy during training."
        )

    q_raw = np.load(q_path).astype(np.float32)

    if os.path.exists(u_branch_path):
        u_all = np.load(u_branch_path).astype(np.float32)
        print("Loaded saved normalized branch input:", u_branch_path)
    else:
        u_all = None
        print("WARNING: u_branch file not found. Use formula normalization instead.")

    if os.path.exists(ls_path):
        ls = np.load(ls_path)
    else:
        ls = None

    if os.path.exists(saved_sensor_path):
        sensor_points = np.load(saved_sensor_path).astype(np.float32)
        print("Loaded saved branch sensor points:", saved_sensor_path)
    else:
        raise FileNotFoundError(
            "branch_sensor_points.npy not found. "
            "For reliable evaluation, please save the exact branch sensor points during training."
        )

    num_sensors = sensor_points.shape[0]

    if q_raw.shape[1] != num_sensors:
        raise ValueError(
            "Mismatch between q_raw and sensor_points:\n"
            f"q_raw.shape[1] = {q_raw.shape[1]}\n"
            f"sensor_points.shape[0] = {num_sensors}"
        )

    if u_all is not None and u_all.shape != q_raw.shape:
        raise ValueError(
            "Mismatch between u_branch and q_raw:\n"
            f"u_all.shape = {u_all.shape}\n"
            f"q_raw.shape = {q_raw.shape}"
        )

    print("\nLoaded saved background-GRF dataset:")
    print("  save_dir =", os.path.abspath(save_dir))
    print("  split =", split)
    print("  q_raw shape =", q_raw.shape)
    print("  sensor_points shape =", sensor_points.shape)
    print("  num_sensors =", num_sensors)

    # =========================
    # 2. query grid: trunk input
    # =========================
    a, b = cfg.a, cfg.b

    m = 81
    x = np.linspace(0, a, m)
    y = np.linspace(0, b, m)
    X_grid, Y_grid = np.meshgrid(x, y)

    trunk_input = np.vstack([X_grid.ravel(), Y_grid.ravel()]).T.astype(np.float32)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    np.save(os.path.join(test_dir, "X_grid.npy"), X_grid)
    np.save(os.path.join(test_dir, "Y_grid.npy"), Y_grid)

    # =========================
    # 3. build and load model once
    # =========================
    model = build_model(cfg, num_sensors=num_sensors)

    print("\nLoading checkpoint:", weight_path)
    model.load_weights(weight_path)

    # =========================
    # 4. sample indices
    # =========================
    num_available = q_raw.shape[0]
    num_eval = min(num_eval_samples, num_available)

    # 默认取前 num_eval 个样本
    sample_indices = list(range(num_eval))

    # 如果你想手动指定样本，可以改成：
    # sample_indices = [0, 1, 2, 3, 4]

    print("\nEvaluate samples:", sample_indices)

    # =========================
    # 5. loop evaluation
    # =========================
    results = []

    for sample_index in sample_indices:
        result = evaluate_one_sample(
            model=model,
            cfg=cfg,
            sensor_points=sensor_points,
            X_grid=X_grid,
            Y_grid=Y_grid,
            trunk_input=trunk_input,
            trunk_tensor=trunk_tensor,
            q_raw=q_raw,
            u_all=u_all,
            ls=ls,
            split=split,
            sample_index=sample_index,
            test_dir=test_dir,
            plot=plot_each_sample,
        )
        results.append(result)

    # =========================
    # 6. save metrics table
    # =========================
    import csv

    csv_path = os.path.join(test_dir, f"metrics_{split}_multi_sample.csv")

    fieldnames = list(results[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    print("\nSaved multi-sample metrics to:", csv_path)

    # =========================
    # 7. summary statistics
    # =========================
    def arr(key):
        return np.array([r[key] for r in results], dtype=np.float64)

    summary_keys = [
        "rel_l2",
        "rmse",
        "peak_ratio",
        "norm_ratio",
        "correlation",
    ]

    print("\nMulti-sample evaluation summary:")
    for key in summary_keys:
        values = arr(key)
        print(
            f"  {key:12s}: "
            f"mean={values.mean():.6e}, "
            f"std={values.std():.6e}, "
            f"min={values.min():.6e}, "
            f"max={values.max():.6e}"
        )

    # best / worst samples by rel_l2
    rel_values = arr("rel_l2")
    best_i = int(np.argmin(rel_values))
    worst_i = int(np.argmax(rel_values))

    print("\nBest sample by relL2:")
    print(results[best_i])

    print("\nWorst sample by relL2:")
    print(results[worst_i])

    # 保存 summary txt
    summary_path = os.path.join(test_dir, f"summary_{split}_multi_sample.txt")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Multi-sample background-GRF evaluation\n")
        f.write(f"save_dir = {os.path.abspath(save_dir)}\n")
        f.write(f"split = {split}\n")
        f.write(f"weight_path = {os.path.abspath(weight_path)}\n")
        f.write(f"num_eval = {num_eval}\n")
        f.write(f"sample_indices = {sample_indices}\n\n")

        for key in summary_keys:
            values = arr(key)
            f.write(
                f"{key}: "
                f"mean={values.mean():.6e}, "
                f"std={values.std():.6e}, "
                f"min={values.min():.6e}, "
                f"max={values.max():.6e}\n"
            )

        f.write("\nBest sample by relL2:\n")
        f.write(str(results[best_i]) + "\n")

        f.write("\nWorst sample by relL2:\n")
        f.write(str(results[worst_i]) + "\n")

    print("\nSaved summary to:", summary_path)
    print("\nSaved results to:", os.path.abspath(test_dir))


if __name__ == "__main__":
    main()