import argparse
import csv
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config.default_config import Config
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform
from validation.truth_series import solve_opposite_ss_plate_by_levy_fd


BC_NAME_MAP = {
    (0, 0, 0, 0): "SSSS",
    (1, 1, 1, 1): "CCCC",
    (0, 1, 0, 1): "SCSC",
    (1, 0, 1, 0): "CSCS",
    (0, 0, 1, 1): "SSCC",
    (1, 1, 0, 0): "CCSS",
}


def load_config(run_dir):
    cfg = Config()
    snapshot_path = os.path.join(run_dir, "config_snapshot.json")
    if os.path.exists(snapshot_path):
        with open(snapshot_path, "r", encoding="utf-8") as f:
            values = json.load(f)
        for key, value in values.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    cfg.save_dir = run_dir
    return cfg


def load_branch_input_info(run_dir):
    info_path = os.path.join(run_dir, "branch_input_info.json")
    if not os.path.exists(info_path):
        return {}
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_bool_setting(value, default):
    if value == "auto":
        return bool(default)
    return value == "true"


def infer_use_bem(branch_info, cfg):
    branch_type = str(branch_info.get("branch_input_type", "")).lower()
    formula = str(branch_info.get("formula", "")).lower()

    if "direct_boundary_code" in branch_type or "bc_bottom" in formula:
        return False
    if branch_type == "dimensionless_physical_load" or formula.strip() == "u_branch = q_raw / q0":
        return True

    return bool(getattr(cfg, "use_bem", True))


def bc_to_name(bc):
    return BC_NAME_MAP.get(tuple(int(x) for x in bc), "".join("SCF"[int(x)] for x in bc))


def build_model(cfg, branch_input_dim, use_bem, use_mixing):
    output_transform = apply_boundary_output_transform if cfg.use_output_transform else None
    model = DeepONetBoundary(
        branch_input_dim=branch_input_dim,
        trunk_input_dim=cfg.trunk_input_dim,
        branch_hidden=cfg.branch_hidden,
        trunk_hidden=cfg.trunk_hidden,
        emb_dim=cfg.emb_dim,
        bc_layers=cfg.bc_layers,
        mix_layers=cfg.mix_layers,
        use_bem=use_bem,
        use_mixing=use_mixing,
        output_transform=output_transform,
    )
    dummy_u = tf.zeros((1, branch_input_dim), dtype=tf.float32)
    dummy_x = tf.zeros((1, cfg.trunk_input_dim), dtype=tf.float32)
    dummy_bc = tf.zeros((1, 4), dtype=tf.int32)
    _ = model([dummy_u, dummy_x, dummy_bc], training=False)
    return model


def make_eval_grid(a, b, grid_size):
    x = np.linspace(0.0, a, grid_size, dtype=np.float32)
    y = np.linspace(0.0, b, grid_size, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    trunk_input = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)
    return X, Y, trunk_input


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
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    x_unique = np.unique(np.round(sensor_points[:, 0], 12))
    y_unique = np.unique(np.round(sensor_points[:, 1], 12))
    nx = len(x_unique)
    ny = len(y_unique)

    if nx * ny != q_sensor.size:
        raise ValueError(
            "sensor_points do not form a regular tensor grid: "
            f"nx*ny={nx * ny}, q_size={q_sensor.size}"
        )

    order = np.lexsort((sensor_points[:, 0], sensor_points[:, 1]))
    q_grid = q_sensor[order].reshape(ny, nx)

    max_terms = min(nx - 1, ny - 1)
    num_terms = min(num_terms, max_terms)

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

    for m in range(1, num_terms + 1):
        for n in range(1, num_terms + 1):
            basis_sensor = np.sin(m * np.pi * Xs / a) * np.sin(n * np.pi * Ys / b)
            integral_x = np.trapz(q_full * basis_sensor, x_full, axis=1)
            integral_xy = np.trapz(integral_x, y_full)
            q_mn = 4.0 / (a * b) * integral_xy
            denom = D * np.pi**4 * ((m / a) ** 2 + (n / b) ** 2) ** 2
            w_ref += (q_mn / denom) * np.sin(m * np.pi * X_eval / a) * np.sin(
                n * np.pi * Y_eval / b
            )

    return w_ref.astype(np.float32)


def load_external_reference(reference_dir, split, sample_index, bc_name):
    if reference_dir is None:
        return None

    candidates = [
        os.path.join(reference_dir, split, f"sample_{sample_index:04d}_{bc_name}", "w_true.npy"),
        os.path.join(reference_dir, f"sample_{sample_index:04d}_{bc_name}", "w_true.npy"),
        os.path.join(reference_dir, f"w_true_{split}_{sample_index:04d}_{bc_name}.npy"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return np.load(path).astype(np.float32)
    return None


def compute_reference(cfg, sensor_points, q_sensor, X_grid, Y_grid, bc_tuple, reference_dir, split, i):
    bc_name = BC_NAME_MAP.get(bc_tuple, str(bc_tuple))
    external_ref = load_external_reference(reference_dir, split, i, bc_name)
    if external_ref is not None:
        return external_ref, "external"

    if bc_tuple == (0, 0, 0, 0):
        return (
            solve_ssss_plate_by_sine_projection_regular(
                sensor_points=sensor_points,
                q_sensor=q_sensor,
                X_eval=X_grid,
                Y_eval=Y_grid,
                a=cfg.a,
                b=cfg.b,
                D=cfg.D,
                num_terms=getattr(cfg, "truth_val_num_terms", 31),
            ),
            "sine_projection",
        )

    if bc_tuple in [(0, 0, 1, 1), (1, 1, 0, 0)]:
        return (
            solve_opposite_ss_plate_by_levy_fd(
                sensor_points=sensor_points,
                q_sensor=q_sensor,
                X_eval=X_grid,
                Y_eval=Y_grid,
                a=cfg.a,
                b=cfg.b,
                D=cfg.D,
                bc=bc_tuple,
                num_terms=getattr(cfg, "truth_val_num_terms", 31),
                num_ode_points=121,
                stencil_size=7,
            ),
            "levy_fd",
        )

    return None, "missing_reference"


def predict_one(model, trunk_tensor, trunk_input, u_branch, bc, grid_shape):
    branch_input = np.repeat(u_branch[None, :], trunk_input.shape[0], axis=0).astype(np.float32)
    bc_input = np.repeat(bc[None, :], trunk_input.shape[0], axis=0).astype(np.int32)
    pred = model(
        [
            tf.convert_to_tensor(branch_input, dtype=tf.float32),
            trunk_tensor,
            tf.convert_to_tensor(bc_input, dtype=tf.int32),
        ],
        training=False,
    )
    return pred.numpy().reshape(grid_shape)


def error_metrics(w_pred, w_true):
    abs_err = np.abs(w_pred - w_true)
    true_peak = np.max(np.abs(w_true))
    pred_peak = np.max(np.abs(w_pred))
    true_norm = np.linalg.norm(w_true.ravel())
    pred_norm = np.linalg.norm(w_pred.ravel())
    return {
        "true_peak": float(true_peak),
        "pred_peak": float(pred_peak),
        "peak_ratio": float(pred_peak / (true_peak + 1e-12)),
        "true_norm": float(true_norm),
        "pred_norm": float(pred_norm),
        "rel_l2": float(np.linalg.norm((w_pred - w_true).ravel()) / (true_norm + 1e-12)),
        "rmse": float(np.sqrt(np.mean((w_pred - w_true) ** 2))),
        "abs_err_max": float(np.max(abs_err)),
        "abs_err_mean": float(np.mean(abs_err)),
    }


def summarize_group(rows, metric):
    vals = np.array([r[metric] for r in rows if np.isfinite(r.get(metric, np.nan))], dtype=np.float64)
    if vals.size == 0:
        return None
    return {
        "count": int(vals.size),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "median": float(np.median(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "p75": float(np.percentile(vals, 75)),
        "p90": float(np.percentile(vals, 90)),
        "p95": float(np.percentile(vals, 95)),
        "p99": float(np.percentile(vals, 99)),
    }


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_distribution_plots(rows, out_dir):
    valid = [r for r in rows if np.isfinite(r.get("rel_l2", np.nan))]
    if not valid:
        return

    rel = np.array([r["rel_l2"] for r in valid], dtype=np.float64)
    bc_names = sorted(set(r["bc_name"] for r in valid))

    plt.figure(figsize=(6, 4))
    plt.hist(rel, bins=20, color="#4c78a8", edgecolor="white")
    plt.xlabel("Relative L2 error")
    plt.ylabel("Number of test samples")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rel_l2_histogram.png"), dpi=300)
    plt.close()

    sorted_rel = np.sort(rel)
    cdf = np.arange(1, len(sorted_rel) + 1) / len(sorted_rel)
    plt.figure(figsize=(6, 4))
    plt.plot(sorted_rel, cdf, color="#2f6f4e", linewidth=2)
    plt.xlabel("Relative L2 error")
    plt.ylabel("Cumulative probability")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rel_l2_cdf.png"), dpi=300)
    plt.close()

    data = [
        [r["rel_l2"] for r in valid if r["bc_name"] == name]
        for name in bc_names
    ]
    plt.figure(figsize=(7, 4))
    plt.boxplot(data, labels=bc_names, showfliers=True)
    plt.ylabel("Relative L2 error")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rel_l2_by_bc_boxplot.png"), dpi=300)
    plt.close()


def save_case_plot(X, Y, w_true, w_pred, title, path):
    abs_err = np.abs(w_pred - w_true)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, field, name in zip(axs, [w_true, w_pred, abs_err], ["Reference", "Prediction", "Absolute error"]):
        im = ax.contourf(X, Y, field, levels=50, cmap="jet")
        ax.set_title(name)
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Complete independent test-set evaluation.")
    parser.add_argument("--run-dir", default="outputs_mixed_bc_M3a")
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--weights", default="best_ref_weights")
    parser.add_argument("--grid-size", type=int, default=81)
    parser.add_argument("--reference-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--use-bem",
        choices=["auto", "false", "true"],
        default="auto",
        help="Use boundary embedding inside the model. Auto infers it from branch_input_info.json.",
    )
    parser.add_argument(
        "--use-mixing",
        choices=["auto", "false", "true"],
        default="auto",
        help="Use nonlinear mixing fusion instead of dot-product fusion.",
    )
    args = parser.parse_args()

    cfg = load_config(args.run_dir)
    branch_info = load_branch_input_info(args.run_dir)
    out_dir = os.path.join(args.run_dir, f"complete_{args.split}_evaluation")
    os.makedirs(out_dir, exist_ok=True)

    sensor_points = np.load(os.path.join(args.run_dir, "branch_sensor_points.npy"))
    q_raw = np.load(os.path.join(args.run_dir, f"q_{args.split}_raw.npy"))
    u_branch = np.load(os.path.join(args.run_dir, f"u_{args.split}_branch.npy"))
    bc_all = np.load(os.path.join(args.run_dir, f"bc_{args.split}.npy"))

    ls_path = os.path.join(args.run_dir, f"ls_{args.split}.npy")
    load_id_path = os.path.join(args.run_dir, f"{args.split}_load_id.npy")
    ls_all = np.load(ls_path) if os.path.exists(ls_path) else np.full((len(q_raw),), np.nan)
    load_ids = np.load(load_id_path) if os.path.exists(load_id_path) else np.full((len(q_raw),), -1)

    X_grid, Y_grid, trunk_input = make_eval_grid(cfg.a, cfg.b, args.grid_size)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    use_bem = resolve_bool_setting(args.use_bem, infer_use_bem(branch_info, cfg))
    use_mixing = resolve_bool_setting(args.use_mixing, getattr(cfg, "use_mixing", False))
    model = build_model(
        cfg,
        branch_input_dim=u_branch.shape[1],
        use_bem=use_bem,
        use_mixing=use_mixing,
    )
    weights_path = os.path.join(args.run_dir, args.weights)
    model.load_weights(weights_path)

    num_samples = len(q_raw) if args.max_samples is None else min(args.max_samples, len(q_raw))
    rows = []
    saved_fields = {}

    t0 = time.perf_counter()
    for i in range(num_samples):
        bc = bc_all[i].astype(np.int32)
        bc_tuple = tuple(int(x) for x in bc)
        bc_name = bc_to_name(bc)
        sample_t0 = time.perf_counter()
        w_pred = predict_one(
            model=model,
            trunk_tensor=trunk_tensor,
            trunk_input=trunk_input,
            u_branch=u_branch[i].astype(np.float32),
            bc=bc,
            grid_shape=X_grid.shape,
        )
        inference_ms = (time.perf_counter() - sample_t0) * 1000.0

        w_true, reference_type = compute_reference(
            cfg=cfg,
            sensor_points=sensor_points,
            q_sensor=q_raw[i],
            X_grid=X_grid,
            Y_grid=Y_grid,
            bc_tuple=bc_tuple,
            reference_dir=args.reference_dir,
            split=args.split,
            i=i,
        )

        row = {
            "sample_index": int(i),
            "load_id": int(load_ids[i]),
            "bc_name": bc_name,
            "bc_tuple": str(bc_tuple),
            "ell": float(ls_all[i]),
            "reference_type": reference_type,
            "inference_ms": float(inference_ms),
            "pred_peak": float(np.max(np.abs(w_pred))),
            "pred_norm": float(np.linalg.norm(w_pred.ravel())),
            "pred_min": float(np.min(w_pred)),
            "pred_max": float(np.max(w_pred)),
            "true_peak": np.nan,
            "peak_ratio": np.nan,
            "true_norm": np.nan,
            "pred_norm_ratio": np.nan,
            "rel_l2": np.nan,
            "rmse": np.nan,
            "abs_err_max": np.nan,
            "abs_err_mean": np.nan,
        }

        if w_true is not None:
            metrics = error_metrics(w_pred=w_pred, w_true=w_true)
            row.update(metrics)
            row["pred_norm_ratio"] = row["pred_norm"] / (row["true_norm"] + 1e-12)
            saved_fields[i] = (w_true, w_pred)

        rows.append(row)

    total_eval_time = time.perf_counter() - t0

    fieldnames = list(rows[0].keys())
    write_csv(os.path.join(out_dir, f"{args.split}_per_sample_metrics.csv"), rows, fieldnames)

    metrics = ["rel_l2", "rmse", "abs_err_max", "abs_err_mean", "peak_ratio", "inference_ms"]
    summary_rows = []
    groups = {"overall": rows}
    for name in sorted(set(r["bc_name"] for r in rows)):
        groups[name] = [r for r in rows if r["bc_name"] == name]

    for group_name, group_rows in groups.items():
        for metric in metrics:
            summary = summarize_group(group_rows, metric)
            if summary is None:
                continue
            summary_rows.append({"group": group_name, "metric": metric, **summary})

    write_csv(
        os.path.join(out_dir, f"{args.split}_summary_statistics.csv"),
        summary_rows,
        ["group", "metric", "count", "mean", "std", "median", "min", "max", "p75", "p90", "p95", "p99"],
    )

    metadata = {
        "run_dir": args.run_dir,
        "split": args.split,
        "weights": args.weights,
        "use_bem": bool(use_bem),
        "use_mixing": bool(use_mixing),
        "grid_size": args.grid_size,
        "num_samples": int(num_samples),
        "num_reference_available": int(sum(np.isfinite(r["rel_l2"]) for r in rows)),
        "total_eval_time_seconds": float(total_eval_time),
        "model_parameters": int(model.count_params()),
        "weights_size_mb": float(
            sum(
                os.path.getsize(os.path.join(args.run_dir, name))
                for name in os.listdir(args.run_dir)
                if name.startswith(args.weights)
            )
            / (1024.0**2)
        ),
    }
    with open(os.path.join(out_dir, f"{args.split}_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    if not args.no_plots:
        save_distribution_plots(rows, out_dir)

        valid_rows = [r for r in rows if np.isfinite(r["rel_l2"]) and r["sample_index"] in saved_fields]
        if valid_rows:
            valid_rows = sorted(valid_rows, key=lambda r: r["rel_l2"])
            selected = [
                ("low", valid_rows[0]),
                ("median", valid_rows[len(valid_rows) // 2]),
                ("high", valid_rows[-1]),
            ]
            for label, row in selected:
                w_true, w_pred = saved_fields[row["sample_index"]]
                save_case_plot(
                    X_grid,
                    Y_grid,
                    w_true,
                    w_pred,
                    title=(
                        f"{label}: sample={row['sample_index']}, bc={row['bc_name']}, "
                        f"relL2={row['rel_l2']:.3e}"
                    ),
                    path=os.path.join(out_dir, f"representative_{label}_error_case.png"),
                )

    print("Saved complete evaluation to:", os.path.abspath(out_dir))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
