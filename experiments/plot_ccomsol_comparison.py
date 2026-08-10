import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from experiments.evaluate_complete_test_set import (
    build_model,
    error_metrics,
    infer_use_bem,
    load_branch_input_info,
    load_config,
    make_eval_grid,
    predict_one,
)


def read_metrics(path, bc_name):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("bc_name") != bc_name:
                continue
            rel_l2 = row.get("rel_l2", "")
            if rel_l2 in ("", "nan", "NaN"):
                continue
            row = dict(row)
            for key in [
                "sample_index",
                "load_id",
                "rel_l2",
                "rmse",
                "abs_err_max",
                "true_peak",
                "pred_peak",
                "peak_ratio",
            ]:
                if key in row and row[key] != "":
                    row[key] = float(row[key])
            row["sample_index"] = int(row["sample_index"])
            row["load_id"] = int(row["load_id"])
            rows.append(row)
    return rows


def load_reference(reference_dir, split, sample_index, bc_name):
    path = os.path.join(
        reference_dir,
        split,
        f"sample_{sample_index:04d}_{bc_name}",
        "w_true.npy",
    )
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return np.load(path).astype(np.float32)


def save_metric_summary(rows, out_path):
    rel = np.array([r["rel_l2"] for r in rows], dtype=np.float64)
    peak_ratio = np.array([r["peak_ratio"] for r in rows], dtype=np.float64)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std", "median", "min", "max", "p95"])
        for name, vals in [("rel_l2", rel), ("peak_ratio", peak_ratio)]:
            writer.writerow(
                [
                    name,
                    np.mean(vals),
                    np.std(vals),
                    np.median(vals),
                    np.min(vals),
                    np.max(vals),
                    np.percentile(vals, 95),
                ]
            )


def plot_box(rows, out_path):
    rel = np.array([r["rel_l2"] for r in rows], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=300)
    ax.boxplot(
        [rel],
        labels=["CCCC"],
        widths=0.45,
        patch_artist=True,
        boxprops={"facecolor": "#dbeafe", "edgecolor": "#1f2937", "linewidth": 1.2},
        medianprops={"color": "#ef4444", "linewidth": 1.4},
        whiskerprops={"color": "#1f2937", "linewidth": 1.1},
        capprops={"color": "#1f2937", "linewidth": 1.1},
        flierprops={
            "marker": "o",
            "markerfacecolor": "#2563eb",
            "markeredgecolor": "#1f2937",
            "markersize": 4,
        },
    )
    x = np.ones_like(rel)
    ax.scatter(
        x + np.linspace(-0.06, 0.06, len(rel)),
        rel,
        s=18,
        color="#2563eb",
        alpha=0.85,
        zorder=3,
    )
    ax.set_ylabel("Relative L2 error")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_title("CCCC test-set error distribution")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_peak_scatter(rows, out_path):
    true_peak = np.array([r["true_peak"] for r in rows], dtype=np.float64)
    pred_peak = np.array([r["pred_peak"] for r in rows], dtype=np.float64)
    rel_l2 = np.array([r["rel_l2"] for r in rows], dtype=np.float64)

    vmin = min(np.min(true_peak), np.min(pred_peak))
    vmax = max(np.max(true_peak), np.max(pred_peak))
    pad = 0.06 * (vmax - vmin)

    fig, ax = plt.subplots(figsize=(4.0, 3.5), dpi=300)
    sc = ax.scatter(true_peak, pred_peak, c=rel_l2, cmap="viridis", s=44, edgecolor="#111827")
    ax.plot([vmin - pad, vmax + pad], [vmin - pad, vmax + pad], color="#ef4444", linewidth=1.1)
    ax.set_xlim(vmin - pad, vmax + pad)
    ax.set_ylim(vmin - pad, vmax + pad)
    ax.set_xlabel("COMSOL peak deflection")
    ax.set_ylabel("Predicted peak deflection")
    ax.set_title("CCCC peak-response comparison")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Relative L2 error")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def select_representative_rows(rows):
    rows_sorted = sorted(rows, key=lambda r: r["rel_l2"])
    return [
        ("Low error", rows_sorted[0]),
        ("Median error", rows_sorted[len(rows_sorted) // 2]),
        ("High error", rows_sorted[-1]),
    ]


def plot_representative_cases(cases, fields, X_grid, Y_grid, out_path):
    fig, axes = plt.subplots(len(cases), 3, figsize=(8.6, 7.2), dpi=300)
    for row_idx, (label, row) in enumerate(cases):
        w_true, w_pred = fields[row["sample_index"]]
        abs_err = np.abs(w_pred - w_true)
        vmax = max(np.max(np.abs(w_true)), np.max(np.abs(w_pred)))

        panels = [
            ("COMSOL", w_true, "deflection", 0.0, vmax),
            ("Prediction", w_pred, "deflection", 0.0, vmax),
            ("Absolute error", abs_err, "error", 0.0, np.max(abs_err)),
        ]

        for col_idx, (title, data, cbar_label, vmin, vmax_panel) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            cf = ax.contourf(
                X_grid,
                Y_grid,
                data,
                levels=32,
                cmap="viridis" if col_idx < 2 else "magma",
                vmin=vmin,
                vmax=vmax_panel,
            )
            ax.set_aspect("equal")
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_yticks([0.0, 0.5, 1.0])
            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{label}\n"
                    f"sample {row['sample_index']:04d}\n"
                    f"relL2={row['rel_l2']:.4f}"
                )
            fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03, label=cbar_label)

    fig.suptitle("Representative CCCC predictions against COMSOL references", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot CCCC COMSOL comparison figures.")
    parser.add_argument("--run-dir", default="outputs_mixed_bc - best")
    parser.add_argument("--split", default="test")
    parser.add_argument("--weights", default="best_ref_weights")
    parser.add_argument("--reference-dir", default="comsol_reference/reference_fem")
    parser.add_argument("--bc-name", default="CCCC")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--grid-size", type=int, default=81)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(
        args.run_dir,
        "complete_test_evaluation",
        f"{args.bc_name.lower()}_comsol_plots",
    )
    os.makedirs(out_dir, exist_ok=True)

    metric_path = os.path.join(
        args.run_dir,
        "complete_test_evaluation",
        f"{args.split}_per_sample_metrics.csv",
    )
    rows = read_metrics(metric_path, args.bc_name)
    if not rows:
        raise RuntimeError(f"No {args.bc_name} rows found in {metric_path}")

    cfg = load_config(args.run_dir)
    branch_info = load_branch_input_info(args.run_dir)
    use_bem = infer_use_bem(branch_info, cfg)
    use_mixing = bool(getattr(cfg, "use_mixing", True))

    sensor_points = np.load(os.path.join(args.run_dir, "branch_sensor_points.npy"))
    u_branch = np.load(os.path.join(args.run_dir, f"u_{args.split}_branch.npy"))
    bc_all = np.load(os.path.join(args.run_dir, f"bc_{args.split}.npy"))
    _ = sensor_points

    X_grid, Y_grid, trunk_input = make_eval_grid(cfg.a, cfg.b, args.grid_size)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    model = build_model(
        cfg=cfg,
        branch_input_dim=u_branch.shape[1],
        use_bem=use_bem,
        use_mixing=use_mixing,
    )
    model.load_weights(os.path.join(args.run_dir, args.weights)).expect_partial()

    cases = select_representative_rows(rows)
    fields = {}
    for _, row in cases:
        i = row["sample_index"]
        w_true = load_reference(args.reference_dir, args.split, i, args.bc_name)
        w_pred = predict_one(
            model=model,
            trunk_tensor=trunk_tensor,
            trunk_input=trunk_input,
            u_branch=u_branch[i].astype(np.float32),
            bc=bc_all[i].astype(np.int32),
            grid_shape=X_grid.shape,
        )
        metrics = error_metrics(w_pred, w_true)
        row.update(metrics)
        fields[i] = (w_true, w_pred)

    save_metric_summary(rows, os.path.join(out_dir, f"{args.bc_name}_metric_summary.csv"))
    plot_box(rows, os.path.join(out_dir, f"{args.bc_name}_rel_l2_boxplot.png"))
    plot_peak_scatter(rows, os.path.join(out_dir, f"{args.bc_name}_peak_scatter.png"))
    plot_representative_cases(
        cases=cases,
        fields=fields,
        X_grid=X_grid,
        Y_grid=Y_grid,
        out_path=os.path.join(out_dir, f"{args.bc_name}_representative_cases.png"),
    )

    print(f"Saved CCCC comparison plots to: {os.path.abspath(out_dir)}")
    print("Representative samples:")
    for label, row in cases:
        print(
            f"  {label}: sample_{row['sample_index']:04d}, "
            f"rel_l2={row['rel_l2']:.6f}, peak_ratio={row['peak_ratio']:.6f}"
        )


if __name__ == "__main__":
    main()
