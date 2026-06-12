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


# =========================
# metrics
# =========================
def relative_l2_error(y_pred, y_true, eps=1e-12, denom_tol=1e-6):
    denom = np.linalg.norm(y_true)
    if denom < denom_tol:
        return np.nan
    return np.linalg.norm(y_pred - y_true) / (denom + eps)


def absolute_l2_error(y_pred, y_true):
    return np.linalg.norm(y_pred - y_true)


def rmse(y_pred, y_true):
    return np.sqrt(np.mean((y_pred - y_true) ** 2))


def peak_relative_error(y_pred, y_true, eps=1e-12, denom_tol=1e-8):
    peak_true = np.max(np.abs(y_true))
    peak_pred = np.max(np.abs(y_pred))
    if peak_true < denom_tol:
        return np.nan
    return np.abs(peak_pred - peak_true) / (peak_true + eps)


def summarize_metric(values):
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.nan, np.nan, 0.0
    return float(np.mean(valid)), float(np.std(valid)), float(len(valid) / len(arr))


# =========================
# load amplitude normalization
# =========================
def normalize_load_amplitude(q_sensor, mode="rms"):
    q_sensor = np.asarray(q_sensor, dtype=np.float32)

    if mode == "rms":
        scale = np.sqrt(np.mean(q_sensor ** 2)) + 1e-8
    elif mode == "max":
        scale = np.max(np.abs(q_sensor)) + 1e-8
    elif mode == "none":
        scale = 1.0
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")

    return q_sensor / scale


# =========================
# model
# =========================
def build_model(cfg, num_sensors):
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


def load_latest_checkpoint(save_dir):
    ckpt_candidates = sorted(glob.glob(os.path.join(save_dir, "best_val_weights.index")))
    if not ckpt_candidates:
        raise FileNotFoundError(f"No checkpoint files found in {os.path.abspath(save_dir)}")
    ckpt = ckpt_candidates[-1].replace(".index", "")
    print("Loading checkpoint:", ckpt)
    return ckpt


# =========================
# regular-grid utilities
# =========================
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
    num_terms=50,
):
    """
    四边简支矩形板在规则网格载荷下的双正弦级数数值积分解。
    q_sensor: (Nsensors,)
    X_eval, Y_eval: (ny, nx)
    """
    xs, ys, q_grid = sensor_values_to_regular_grid(sensor_points, q_sensor)

    w_true = np.zeros_like(X_eval, dtype=np.float64)

    for m in range(1, num_terms + 1):
        sin_m_x_grid = np.sin(m * np.pi * xs / a)         # (nx,)
        sin_m_x_eval = np.sin(m * np.pi * X_eval / a)     # (ny, nx)

        for n in range(1, num_terms + 1):
            sin_n_y_grid = np.sin(n * np.pi * ys / b)     # (ny,)
            sin_n_y_eval = np.sin(n * np.pi * Y_eval / b) # (ny, nx)

            basis_grid = np.outer(sin_n_y_grid, sin_m_x_grid)  # (ny, nx)
            integrand = q_grid * basis_grid

            q_mn = (4.0 / (a * b)) * np.trapz(
                np.trapz(integrand, xs, axis=1),
                ys,
                axis=0,
            )

            denom = D * np.pi**4 * (((m / a) ** 2 + (n / b) ** 2) ** 2)
            coef = q_mn / denom

            w_true += coef * (sin_m_x_eval * sin_n_y_eval)

    return w_true



# =========================
# prediction
# =========================
def predict_field(model, normalizer, q_sensor, trunk_input, bc):
    q_branch = normalizer.transform(q_sensor[None, :]).astype(np.float32)
    q_branch = np.repeat(q_branch, trunk_input.shape[0], axis=0)

    pred = model(
        [
            tf.convert_to_tensor(q_branch, dtype=tf.float32),
            tf.convert_to_tensor(trunk_input, dtype=tf.float32),
            bc,
        ],
        training=False,
    )

    n_side = int(np.sqrt(trunk_input.shape[0]))
    return pred.numpy().reshape(n_side, n_side)


# =========================
# visualization
# =========================
def plot_sample_fields(X_eval, Y_eval, w_true, w_pred, ell, save_path):
    abs_err = np.abs(w_true - w_pred)

    fig, axs = plt.subplots(1, 3, figsize=(16, 5))

    c1 = axs[0].contourf(X_eval, Y_eval, w_true, levels=50, cmap="jet")
    axs[0].set_title(f"Analytical, l={ell:.2f}")
    plt.colorbar(c1, ax=axs[0])

    c2 = axs[1].contourf(X_eval, Y_eval, w_pred, levels=50, cmap="jet")
    axs[1].set_title(f"Prediction, l={ell:.2f}")
    plt.colorbar(c2, ax=axs[1])

    c3 = axs[2].contourf(X_eval, Y_eval, abs_err, levels=50, cmap="hot")
    axs[2].set_title(f"Absolute Error, l={ell:.2f}")
    plt.colorbar(c3, ax=axs[2])

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()




# =========================
# main
# =========================
def main():
    cfg = Config()
    set_seed(cfg.seed)

    save_dir = cfg.save_dir
    eval_dir = os.path.join(save_dir, "eval_corr_lengths_regular")
    os.makedirs(eval_dir, exist_ok=True)

    # 1. sensor points（与训练一致）
    sensor_points = generate_sensor_points(
        a=cfg.a,
        b=cfg.b,
        num_points_per_axis=cfg.num_points_per_axis,
        corner_radius=cfg.corner_radius,
        corner_m=cfg.corner_m,
    )
    num_sensors = sensor_points.shape[0]

    # 2. evaluation grid
    m_eval = 41
    x = np.linspace(0, cfg.a, m_eval)
    y = np.linspace(0, cfg.b, m_eval)
    X_eval, Y_eval = np.meshgrid(x, y)
    trunk_input = np.vstack([X_eval.ravel(), Y_eval.ravel()]).T.astype(np.float32)

    # 3. load model + normalizer
    weight_path = load_latest_checkpoint(save_dir)
    normalizer = joblib.load(os.path.join(save_dir, "u_normalizer.pkl"))

    model = build_model(cfg, num_sensors=num_sensors)
    model.load_weights(weight_path)

    # fixed SSSS
    bc = tf.constant([[0, 0, 0, 0]] * trunk_input.shape[0], dtype=tf.int32)

    # 4. evaluation setup
    #corr_lengths = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    corr_lengths = [0.8]
    num_samples_per_l = 10
    num_terms = 25
    load_norm_mode = "rms"   # "rms", "max", "none"

    results = {
        "corr_lengths": [],
        "rel_l2_mean": [],
        "rel_l2_std": [],
        "rel_l2_valid_ratio": [],
        "abs_l2_mean": [],
        "abs_l2_std": [],
        "rmse_mean": [],
        "rmse_std": [],
        "peak_rel_mean": [],
        "peak_rel_std": [],
        "peak_rel_valid_ratio": [],
    }

    for ell in corr_lengths:
        rel_l2_list = []
        abs_l2_list = []
        rmse_list = []
        peak_rel_list = []

        for k in range(num_samples_per_l):
            q_sensor = generate_rff_grf(
                sensor_points,
                length_scale=ell,
                num_samples=1,
                num_features=cfg.rff_features,
            )[0].astype(np.float32)

            # 统一载荷幅值，提升不同 ell 之间可比性
            q_sensor = normalize_load_amplitude(q_sensor, mode=load_norm_mode)

            # prediction
            w_pred = predict_field(model, normalizer, q_sensor, trunk_input, bc)

            # analytical/reference solution by direct integration on regular grid
            w_true = solve_ssss_plate_series_from_regular_load(
                sensor_points=sensor_points,
                q_sensor=q_sensor,
                X_eval=X_eval,
                Y_eval=Y_eval,
                a=cfg.a,
                b=cfg.b,
                D=cfg.D,
                num_terms=num_terms,
            )

            # metrics
            rel_l2_list.append(relative_l2_error(w_pred, w_true))
            abs_l2_list.append(absolute_l2_error(w_pred, w_true))
            rmse_list.append(rmse(w_pred, w_true))
            peak_rel_list.append(peak_relative_error(w_pred, w_true))

            # save one sample figure
            if k == 0:
                plot_sample_fields(
                    X_eval, Y_eval, w_true, w_pred, ell,
                    save_path=os.path.join(eval_dir, f"field_compare_l_{ell:.2f}.pdf")
                )

        rel_mean, rel_std, rel_valid_ratio = summarize_metric(rel_l2_list)
        abs_mean, abs_std, _ = summarize_metric(abs_l2_list)
        rmse_mean_val, rmse_std_val, _ = summarize_metric(rmse_list)
        peak_mean, peak_std, peak_valid_ratio = summarize_metric(peak_rel_list)

        results["corr_lengths"].append(ell)
        results["rel_l2_mean"].append(rel_mean)
        results["rel_l2_std"].append(rel_std)
        results["rel_l2_valid_ratio"].append(rel_valid_ratio)
        results["abs_l2_mean"].append(abs_mean)
        results["abs_l2_std"].append(abs_std)
        results["rmse_mean"].append(rmse_mean_val)
        results["rmse_std"].append(rmse_std_val)
        results["peak_rel_mean"].append(peak_mean)
        results["peak_rel_std"].append(peak_std)
        results["peak_rel_valid_ratio"].append(peak_valid_ratio)

        print(
            f"l={ell:.2f} | "
            f"relL2 mean={rel_mean:.6e}, std={rel_std:.6e}, valid={rel_valid_ratio:.2f} | "
            f"absL2 mean={abs_mean:.6e} | "
            f"RMSE mean={rmse_mean_val:.6e} | "
            f"peakRel mean={peak_mean:.6e}, valid={peak_valid_ratio:.2f}"
        )

    # 5. plot summary curves
    corr_arr = np.array(results["corr_lengths"], dtype=np.float32)

    plt.figure(figsize=(7, 5))
    plt.errorbar(
        corr_arr,
        np.array(results["rel_l2_mean"], dtype=np.float32),
        yerr=np.array(results["rel_l2_std"], dtype=np.float32),
        marker="o",
        capsize=4,
    )
    plt.xlabel("Correlation length")
    plt.ylabel("Relative L2 error")
    plt.title("Relative L2 error vs correlation length")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "corr_length_vs_rel_l2.pdf"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.errorbar(
        corr_arr,
        np.array(results["rmse_mean"], dtype=np.float32),
        yerr=np.array(results["rmse_std"], dtype=np.float32),
        marker="o",
        capsize=4,
    )
    plt.xlabel("Correlation length")
    plt.ylabel("RMSE")
    plt.title("RMSE vs correlation length")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "corr_length_vs_rmse.pdf"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.errorbar(
        corr_arr,
        np.array(results["peak_rel_mean"], dtype=np.float32),
        yerr=np.array(results["peak_rel_std"], dtype=np.float32),
        marker="o",
        capsize=4,
    )
    plt.xlabel("Correlation length")
    plt.ylabel("Peak relative error")
    plt.title("Peak relative error vs correlation length")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "corr_length_vs_peak_rel.pdf"), bbox_inches="tight")
    plt.close()

    # 6. save data
    np.savez(
        os.path.join(eval_dir, "corr_length_metrics_regular.npz"),
        corr_lengths=np.array(results["corr_lengths"], dtype=np.float32),
        rel_l2_mean=np.array(results["rel_l2_mean"], dtype=np.float32),
        rel_l2_std=np.array(results["rel_l2_std"], dtype=np.float32),
        rel_l2_valid_ratio=np.array(results["rel_l2_valid_ratio"], dtype=np.float32),
        abs_l2_mean=np.array(results["abs_l2_mean"], dtype=np.float32),
        abs_l2_std=np.array(results["abs_l2_std"], dtype=np.float32),
        rmse_mean=np.array(results["rmse_mean"], dtype=np.float32),
        rmse_std=np.array(results["rmse_std"], dtype=np.float32),
        peak_rel_mean=np.array(results["peak_rel_mean"], dtype=np.float32),
        peak_rel_std=np.array(results["peak_rel_std"], dtype=np.float32),
        peak_rel_valid_ratio=np.array(results["peak_rel_valid_ratio"], dtype=np.float32),
    )

    with open(os.path.join(eval_dir, "summary.txt"), "w", encoding="utf-8") as f:
        for i, ell in enumerate(results["corr_lengths"]):
            f.write(
                f"l={ell:.2f} | "
                f"relL2 mean={results['rel_l2_mean'][i]:.6e}, std={results['rel_l2_std'][i]:.6e}, valid={results['rel_l2_valid_ratio'][i]:.2f} | "
                f"absL2 mean={results['abs_l2_mean'][i]:.6e}, std={results['abs_l2_std'][i]:.6e} | "
                f"RMSE mean={results['rmse_mean'][i]:.6e}, std={results['rmse_std'][i]:.6e} | "
                f"peakRel mean={results['peak_rel_mean'][i]:.6e}, std={results['peak_rel_std'][i]:.6e}, valid={results['peak_rel_valid_ratio'][i]:.2f}\n"
            )

    


if __name__ == "__main__":
    main()