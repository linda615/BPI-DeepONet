import os
import csv
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from config.default_config import Config
from data.dataset import set_seed
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform
from utils.normalizer import load_u_normalizer, transform_u
from main_ssss_dst_branch import q_samples_to_sine_modal_branch


def load_config(save_dir):
    cfg = Config()
    snapshot_path = os.path.join(save_dir, "config_snapshot.json")
    if os.path.exists(snapshot_path):
        with open(snapshot_path, "r", encoding="utf-8") as f:
            values = json.load(f)
        for key, value in values.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    cfg.save_dir = save_dir
    return cfg


def load_branch_input_info(save_dir):
    info_path = os.path.join(save_dir, "branch_input_info.json")
    if not os.path.exists(info_path):
        return {}
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_branch_mode(branch_info, u_all_available, normalizer_available):
    branch_type = str(branch_info.get("branch_input_type", "")).lower()
    if branch_type == "ssss_sine_modal_coefficients":
        return "saved" if u_all_available else "dst"
    if normalizer_available:
        return "normalizer"
    if u_all_available:
        return "saved"
    return "raw"


def relative_l2_error(y_pred, y_true):
    return np.linalg.norm(y_pred - y_true) / (np.linalg.norm(y_true) + 1e-8)


def summarize_metric(rows, metric):
    values = np.array(
        [
            float(row[metric])
            for row in rows
            if metric in row and np.isfinite(float(row[metric]))
        ],
        dtype=np.float64,
    )

    if values.size == 0:
        return None

    return {
        "metric": metric,
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
    }


def write_summary_statistics(results, out_path):
    metrics = [
        "rel_l2",
        "rmse",
        "peak_ratio",
        "norm_ratio",
        "correlation",
        "true_peak",
        "pred_peak",
        "true_norm",
        "pred_norm",
        "true_rms",
        "pred_rms",
    ]

    summary_rows = []
    for metric in metrics:
        summary = summarize_metric(results, metric)
        if summary is not None:
            summary_rows.append(summary)

    fieldnames = [
        "metric",
        "count",
        "mean",
        "std",
        "median",
        "min",
        "max",
        "p75",
        "p90",
        "p95",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_rows


def build_model(cfg, num_sensors):
    """
    Rebuild the same model structure as used in training.
    Ensure all architecture parameters strictly mirror cfg settings.
    """
    output_transform = apply_boundary_output_transform if getattr(cfg, "use_output_transform", False) else None
    use_bem = getattr(cfg, "use_bem", True)

    model = DeepONetBoundary(
        branch_input_dim=num_sensors,
        trunk_input_dim=cfg.trunk_input_dim,
        branch_hidden=cfg.branch_hidden,
        trunk_hidden=cfg.trunk_hidden,
        emb_dim=cfg.emb_dim,
        bc_layers=cfg.bc_layers,
        mix_layers=cfg.mix_layers,
        use_bem=use_bem,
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


def resolve_load_and_branch_input(
    q_sample,
    u_all_sample,
    cfg,
    load_mode="auto",
    branch_mode="auto",
    normalizer=None,
    sensor_points=None,
    dst_feature_kind="Q",
):
    """
    Safely resolves physical load q_phys (for truth solver) and normalized
    branch input u_sensor (for DeepONet branch input).

    load_mode:
        "pure_grf" or "physical": q_sample is already the physical load.
        "background_grf": q_sample is a zero-mean GRF perturbation and the
            physical load is q0 * (1 + alpha * q_sample).
        "auto": preserve the old mean-based behavior.

    branch_mode:
        "normalizer": use the saved u_normalizer.pkl from main_before.py.
        "saved": use u_all_sample loaded from u_<split>_branch.npy.
        "raw": use q_sample directly as branch input.
        "dst": compute SSSS sine modal coefficients from q_sample.
        "dst_q": same as "dst" with Q_mn features.
        "dst_w": use plate-response modal coefficients W_mn.
        "background_feature": use (q_phys - q0) / (q0 * alpha).
        "auto": preserve the old behavior.
    """
    q0_bg = getattr(cfg, "background_q0", 1.0)
    alpha_grf = getattr(cfg, "background_alpha", 0.2)

    q_sample = q_sample.astype(np.float32)

    if load_mode in ("pure_grf", "physical"):
        q_phys = q_sample
    elif load_mode == "background_grf":
        q_phys = (q0_bg * (1.0 + alpha_grf * q_sample)).astype(np.float32)
    elif load_mode == "auto":
        q_mean = float(np.mean(q_sample))
        if abs(q_mean) < 0.5 * abs(q0_bg) and abs(q0_bg) > 1e-6:
            q_phys = (q0_bg * (1.0 + alpha_grf * q_sample)).astype(np.float32)
        else:
            q_phys = q_sample
    else:
        raise ValueError(f"Unknown load_mode: {load_mode}")

    if branch_mode == "normalizer":
        if normalizer is None:
            raise ValueError("branch_mode='normalizer' requires a saved normalizer.")
        u_sensor = transform_u(normalizer, q_sample).astype(np.float32)
    elif branch_mode == "saved":
        if u_all_sample is None:
            raise ValueError("branch_mode='saved' requires u_<split>_branch.npy.")
        u_sensor = u_all_sample.astype(np.float32)
    elif branch_mode == "raw":
        u_sensor = q_sample.astype(np.float32)
    elif branch_mode in ("dst", "dst_q", "dst_w"):
        if sensor_points is None:
            raise ValueError(f"branch_mode='{branch_mode}' requires sensor_points.")
        feature_kind = dst_feature_kind
        if branch_mode == "dst_q":
            feature_kind = "Q"
        elif branch_mode == "dst_w":
            feature_kind = "W"
        u_sensor = q_samples_to_sine_modal_branch(
            q_sample[None, :],
            sensor_points=sensor_points,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            feature_kind=feature_kind,
        )[0].astype(np.float32)
    elif branch_mode == "background_feature":
        if abs(q0_bg * alpha_grf) < 1e-12:
            u_sensor = (q_phys / q0_bg).astype(np.float32)
        else:
            u_sensor = ((q_phys - q0_bg) / (q0_bg * alpha_grf)).astype(np.float32)
    elif branch_mode == "auto":
        if u_all_sample is not None:
            u_sensor = u_all_sample.astype(np.float32)
        else:
            if load_mode == "pure_grf":
                u_sensor = q_sample.astype(np.float32)
            elif abs(q0_bg * alpha_grf) < 1e-12:
                u_sensor = (q_phys / q0_bg).astype(np.float32)
            else:
                u_sensor = ((q_phys - q0_bg) / (q0_bg * alpha_grf)).astype(np.float32)
    else:
        raise ValueError(f"Unknown branch_mode: {branch_mode}")

    return q_phys, u_sensor


def sensor_values_to_regular_grid(sensor_points, q_sensor):
    """
    Reshape flattened sensor coordinates and load values into regular 2D grid vectors.
    """
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    x_unique = np.unique(np.round(sensor_points[:, 0], 12))
    y_unique = np.unique(np.round(sensor_points[:, 1], 12))

    nx = len(x_unique)
    ny = len(y_unique)

    if nx * ny != q_sensor.size:
        raise ValueError(
            f"Sensor points do not form a regular tensor grid: nx*ny={nx*ny}, q_size={q_sensor.size}"
        )

    order = np.lexsort((sensor_points[:, 0], sensor_points[:, 1]))
    q_sorted = q_sensor[order]
    q_grid = q_sorted.reshape(ny, nx)
    return x_unique, y_unique, q_grid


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

    控制方程： D * ∇⁴w = q
    四边简支边界： w = 0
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

    # 1) 补充边界点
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

    # 2) 限制有效模态数
    max_terms_x = max(len(xs) - 2, 1)
    max_terms_y = max(len(ys) - 2, 1)

    num_terms_eff = min(num_terms, max_terms_x, max_terms_y)

    trapz = getattr(np, "trapezoid", np.trapz)
    w_true = np.zeros_like(X_eval, dtype=np.float64)

    # 3) 双正弦级数积分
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


# Alias function to maintain backwards compatibility
def solve_ssss_plate_by_sine_projection_regular(*args, **kwargs):
    return solve_ssss_plate_series_from_regular_load(*args, **kwargs)


def _apply_compact_colorbar(cbar):
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))
    cbar.formatter = formatter
    cbar.locator = MaxNLocator(nbins=5)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=8)
    cbar.ax.yaxis.get_offset_text().set_fontsize(8)


def plot_results(
    X_grid,
    Y_grid,
    w_true,
    w_pred,
    q_grid=None,
    q_x=None,
    q_y=None,
    title_prefix=None,
    save_path=None,
    sample_index=None,
    ell=None,
    load_label="Pure GRF",
):
    """
    Plot reference solution, prediction, and absolute error.
    """
    abs_err = np.abs(w_true - w_pred)

    vmin = min(np.min(w_true), np.min(w_pred))
    vmax = max(np.max(w_true), np.max(w_pred))
    levels_w = np.linspace(vmin, vmax, 41)

    err_vmax = max(float(np.max(abs_err)), 1e-15)
    levels_err = np.linspace(0.0, err_vmax, 41)

    if sample_index is not None:
        if ell is None or np.isnan(ell):
            main_title = f"{load_label} Sample #{sample_index:04d}"
        else:
            main_title = rf"{load_label} Sample #{sample_index:04d} ($l={ell:.2f}$)"
    elif title_prefix is not None:
        main_title = title_prefix
    else:
        main_title = load_label

    ncols = 4 if q_grid is not None else 3
    fig_width = 16.2 if q_grid is not None else 12.8
    fig, axs = plt.subplots(
        1,
        ncols,
        figsize=(fig_width, 3.8),
        dpi=300,
        constrained_layout=True,
    )
    axs = np.atleast_1d(axs)

    col = 0
    if q_grid is not None:
        if q_x is None or q_y is None:
            q_x = X_grid[0, :]
            q_y = Y_grid[:, 0]
        QX, QY = np.meshgrid(q_x, q_y)
        q_abs = max(abs(float(np.min(q_grid))), abs(float(np.max(q_grid))), 1e-15)
        q_levels = np.linspace(-q_abs, q_abs, 41)
        cq = axs[col].contourf(QX, QY, q_grid, levels=q_levels, cmap="jet")
        axs[col].set_title(r"(a) Load $q(x,y)$")
        cbar_q = fig.colorbar(cq, ax=axs[col], fraction=0.046, pad=0.03)
        _apply_compact_colorbar(cbar_q)
        col += 1

    labels = ["(a)", "(b)", "(c)"] if q_grid is None else ["(b)", "(c)", "(d)"]

    c1 = axs[col].contourf(X_grid, Y_grid, w_true, levels=levels_w, cmap="jet")
    axs[col].set_title(rf"{labels[0]} Reference $w(x,y)$")
    cbar1 = fig.colorbar(c1, ax=axs[col], fraction=0.046, pad=0.03)
    _apply_compact_colorbar(cbar1)
    col += 1

    c2 = axs[col].contourf(X_grid, Y_grid, w_pred, levels=levels_w, cmap="jet")
    axs[col].set_title(rf"{labels[1]} Prediction $\hat{{w}}(x,y)$")
    cbar2 = fig.colorbar(c2, ax=axs[col], fraction=0.046, pad=0.03)
    _apply_compact_colorbar(cbar2)
    col += 1

    c3 = axs[col].contourf(X_grid, Y_grid, abs_err, levels=levels_err, cmap="magma")
    axs[col].set_title(rf"{labels[2]} Absolute Error $|w-\hat{{w}}|$")
    cbar3 = fig.colorbar(c3, ax=axs[col], fraction=0.046, pad=0.03)
    _apply_compact_colorbar(cbar3)

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])

    fig.suptitle(main_title, fontsize=13)

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", pad_inches=0.06)

    plt.close(fig)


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
    normalizer,
    load_mode,
    branch_mode,
    dst_feature_kind,
    w_true_saved,
    ls,
    split,
    sample_index,
    test_dir,
    plot=False,
):
    """
    Evaluate one saved GRF sample.
    """
    q_sample = q_raw[sample_index]
    u_sample = u_all[sample_index] if u_all is not None else None

    # Safely resolve physical load (for truth solver) and u_sensor (for DeepONet branch)
    q_phys, u_sensor = resolve_load_and_branch_input(
        q_sample,
        u_sample,
        cfg,
        load_mode=load_mode,
        branch_mode=branch_mode,
        normalizer=normalizer,
        sensor_points=sensor_points,
        dst_feature_kind=dst_feature_kind,
    )

    ell = float(ls[sample_index]) if ls is not None else np.nan

    # 1. Reference Solution: Prefer saved high-resolution ground truth if available
    if w_true_saved is not None and sample_index < len(w_true_saved):
        w_true = w_true_saved[sample_index].astype(np.float32)
    else:
        w_true = solve_ssss_plate_series_from_regular_load(
            sensor_points=sensor_points,
            q_sensor=q_phys,  # Pass corrected physical load
            X_eval=X_grid,
            Y_eval=Y_grid,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            num_terms=getattr(cfg, "truth_val_num_terms", 15),
        )

    # Align ground truth shape to grid
    w_true = w_true.reshape(X_grid.shape)

    # 2. Branch Input Construction
    branch_input = make_branch_input(
        load_values_on_sensors=u_sensor,
        num_query_points=trunk_input.shape[0],
    )

    # 3. BC Encoding matching Config
    bc_val = getattr(cfg, "ssss_bc_code", [0, 0, 0, 0])
    bc = tf.constant([bc_val] * trunk_input.shape[0], dtype=tf.int32)

    # 4. Model Prediction
    pred = model(
        [
            tf.convert_to_tensor(branch_input, dtype=tf.float32),
            trunk_tensor,
            bc,
        ],
        training=False,
    )

    w_pred = pred.numpy().reshape(X_grid.shape)

    # 5. Metrics Calculation
    rel_l2 = relative_l2_error(w_pred, w_true)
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
        "q_mode": load_mode,
        "branch_mode": branch_mode,
        "q_sample_mean": np.mean(q_sample),
        "q_phys_mean": np.mean(q_phys),
        "u_sensor_mean": np.mean(u_sensor),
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
        np.save(os.path.join(sample_dir, "q_phys.npy"), q_phys)
        np.save(os.path.join(sample_dir, "u_sensor.npy"), u_sensor)

        load_label = {
            "pure_grf": "Pure GRF",
            "background_grf": "Background GRF",
            "auto": "GRF",
        }.get(load_mode, load_mode)
        q_x, q_y, q_grid = sensor_values_to_regular_grid(sensor_points, q_phys)

        plot_results(
            X_grid=X_grid,
            Y_grid=Y_grid,
            w_true=w_true,
            w_pred=w_pred,
            q_grid=q_grid,
            q_x=q_x,
            q_y=q_y,
            sample_index=sample_index,
            ell=ell,
            load_label=load_label,
            save_path=os.path.join(sample_dir, "reference_prediction_error.pdf"),
        )

    return result, w_true


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate saved SSSS GRF samples."
    )
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-eval-samples", type=int, default=10)
    parser.add_argument("--grid-size", type=int, default=81)
    parser.add_argument(
        "--load-mode",
        default="pure_grf",
        choices=["pure_grf", "physical", "background_grf", "auto"],
        help=(
            "Use pure_grf/physical when q_<split>_raw.npy already stores the "
            "physical load. Use background_grf only when q_<split>_raw.npy stores "
            "a zero-mean perturbation g."
        ),
    )
    parser.add_argument(
        "--branch-mode",
        default="auto",
        choices=[
            "auto",
            "normalizer",
            "saved",
            "raw",
            "dst",
            "dst_q",
            "dst_w",
            "background_feature",
        ],
        help=(
            "Use auto for normalizer-based main_before.py and DST-based "
            "main_ssss_dst_branch.py outputs."
        ),
    )
    parser.add_argument("--weights", default="weights_epoch_5000")
    parser.add_argument("--no-cache-truth", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    base_cfg = Config()
    save_dir = args.save_dir or base_cfg.save_dir
    cfg = load_config(save_dir)
    set_seed(cfg.seed)

    split = args.split
    num_eval_samples = args.num_eval_samples
    plot_each_sample = not args.no_plots

    test_dir = os.path.join(save_dir, f"multi_sample_eval_{split}")
    os.makedirs(test_dir, exist_ok=True)

    weight_path = os.path.join(save_dir, args.weights)

    q_path = os.path.join(save_dir, f"q_{split}_raw.npy")
    ls_path = os.path.join(save_dir, f"ls_{split}.npy")
    u_branch_path = os.path.join(save_dir, f"u_{split}_branch.npy")
    w_true_path = os.path.join(save_dir, f"w_{split}_true.npy")
    saved_sensor_path = os.path.join(save_dir, "branch_sensor_points.npy")

    if not os.path.exists(q_path):
        raise FileNotFoundError(f"Cannot find {q_path}.")

    q_raw = np.load(q_path).astype(np.float32)

    u_all = np.load(u_branch_path).astype(np.float32) if os.path.exists(u_branch_path) else None
    
    # If a previously calculated erroneous w_val_true.npy exists, delete or recompute it
    if os.path.exists(w_true_path) and not args.no_cache_truth:
        w_true_saved = np.load(w_true_path).astype(np.float32)
        print(f"[Info] Loaded saved ground truth from: {w_true_path}")
    else:
        w_true_saved = None

    ls = np.load(ls_path) if os.path.exists(ls_path) else None

    if os.path.exists(saved_sensor_path):
        sensor_points = np.load(saved_sensor_path).astype(np.float32)
    else:
        raise FileNotFoundError(f"Cannot find {saved_sensor_path}.")

    branch_info = load_branch_input_info(save_dir)
    dst_feature_kind = str(branch_info.get("feature_kind", "Q"))
    requested_branch_mode = args.branch_mode
    branch_mode = requested_branch_mode
    normalizer_available = os.path.exists(os.path.join(save_dir, "u_normalizer.pkl"))
    if branch_mode == "auto":
        branch_mode = infer_branch_mode(
            branch_info=branch_info,
            u_all_available=u_all is not None,
            normalizer_available=normalizer_available,
        )

    normalizer = None
    normalizer_path = os.path.join(save_dir, "u_normalizer.pkl")
    if branch_mode == "normalizer":
        if not os.path.exists(normalizer_path):
            raise FileNotFoundError(
                f"Cannot find {normalizer_path}. main_before.py should save it."
            )
        normalizer = load_u_normalizer(normalizer_path)

    print("\nEvaluation modes:")
    print(f"  load_mode   = {args.load_mode}")
    print(f"  branch_mode = {branch_mode} (requested: {requested_branch_mode})")
    if branch_mode in ("dst", "dst_q", "dst_w", "saved"):
        print(f"  dst_feature = {dst_feature_kind}")
    print(f"  cache_truth = {not args.no_cache_truth}")

    branch_input_dim = (
        u_all.shape[1]
        if u_all is not None
        else sensor_points.shape[0]
    )

    # Query Grid
    m = args.grid_size
    x = np.linspace(0, cfg.a, m)
    y = np.linspace(0, cfg.b, m)
    X_grid, Y_grid = np.meshgrid(x, y)

    trunk_input = np.vstack([X_grid.ravel(), Y_grid.ravel()]).T.astype(np.float32)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    np.save(os.path.join(test_dir, "X_grid.npy"), X_grid)
    np.save(os.path.join(test_dir, "Y_grid.npy"), Y_grid)

    # Model Initialization
    model = build_model(cfg, num_sensors=branch_input_dim)
    print("\nLoading checkpoint:", weight_path)
    model.load_weights(weight_path)

    num_eval = min(num_eval_samples, q_raw.shape[0])
    sample_indices = list(range(num_eval))

    results = []
    w_true_list = []
    for sample_index in sample_indices:
        result, w_true_i = evaluate_one_sample(
            model=model,
            cfg=cfg,
            sensor_points=sensor_points,
            X_grid=X_grid,
            Y_grid=Y_grid,
            trunk_input=trunk_input,
            trunk_tensor=trunk_tensor,
            q_raw=q_raw,
            u_all=u_all,
            normalizer=normalizer,
            load_mode=args.load_mode,
            branch_mode=branch_mode,
            dst_feature_kind=dst_feature_kind,
            w_true_saved=w_true_saved,
            ls=ls,
            split=split,
            sample_index=sample_index,
            test_dir=test_dir,
            plot=plot_each_sample,
        )
        results.append(result)
        w_true_list.append(w_true_i)

    # Save newly computed accurate ground truth array for reuse
    if w_true_saved is None and len(w_true_list) > 0 and not args.no_cache_truth:
        w_true_arr = np.array(w_true_list, dtype=np.float32)
        np.save(w_true_path, w_true_arr)
        print(f"\n[Auto-Cache] Saved corrected ground truth array ({w_true_arr.shape}) to: {w_true_path}")

    # Save CSV
    csv_path = os.path.join(test_dir, f"metrics_{split}_multi_sample.csv")
    fieldnames = list(results[0].keys())

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\nSaved multi-sample metrics to:", csv_path)

    summary_path = os.path.join(test_dir, f"summary_{split}_multi_sample.csv")
    summary_rows = write_summary_statistics(results, summary_path)
    print("Saved summary statistics to:", summary_path)

    print("\nSummary statistics:")
    for row in summary_rows:
        if row["metric"] in {"rel_l2", "rmse", "peak_ratio", "norm_ratio", "correlation"}:
            print(
                f"  {row['metric']}: "
                f"mean={row['mean']:.6e}, "
                f"std={row['std']:.6e}, "
                f"median={row['median']:.6e}, "
                f"P75={row['p75']:.6e}, "
                f"P90={row['p90']:.6e}, "
                f"P95={row['p95']:.6e}, "
                f"max={row['max']:.6e}"
            )


if __name__ == "__main__":
    main()
