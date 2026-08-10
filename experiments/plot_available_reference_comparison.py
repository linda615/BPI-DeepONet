import argparse
import csv
import os
import re
from matplotlib.ticker import ScalarFormatter

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from experiments.evaluate_complete_test_set import (
    BC_NAME_MAP,
    build_model,
    compute_reference,
    error_metrics,
    infer_use_bem,
    load_branch_input_info,
    load_config,
    make_eval_grid,
    predict_one,
)


BC_ORDER = ["SSSS", "CCCC", "SCSC", "CSCS", "SSCC", "CCSS"]
BC_COLOR = {
    "SSSS": "#2563eb",
    "CCCC": "#dc2626",
    "SCSC": "#16a34a",
    "CSCS": "#ca8a04",
    "SSCC": "#7c3aed",
    "CCSS": "#0891b2",
}

EXTERNAL_DIR_RE = re.compile(r"sample_(\d{4})_([A-Z]+)$")


def parse_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def read_available_rows(path, reference_type):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel_l2 = parse_float(row.get("rel_l2"))
            if not np.isfinite(rel_l2):
                continue
            if reference_type != "all" and row.get("reference_type") != reference_type:
                continue

            parsed = dict(row)
            int_keys = ["sample_index", "load_id"]
            float_keys = [
                "rel_l2",
                "rmse",
                "abs_err_max",
                "abs_err_mean",
                "true_peak",
                "pred_peak",
                "peak_ratio",
                "true_norm",
                "pred_norm",
                "pred_norm_ratio",
            ]
            for key in int_keys:
                parsed[key] = int(float(parsed[key]))
            for key in float_keys:
                parsed[key] = parse_float(parsed.get(key))
            rows.append(parsed)

    return rows


def scan_external_reference_rows(reference_dir, split):
    split_dir = os.path.join(reference_dir, split)
    if not os.path.isdir(split_dir):
        return []

    rows = []
    for name in os.listdir(split_dir):
        match = EXTERNAL_DIR_RE.match(name)
        if match is None:
            continue
        sample_index = int(match.group(1))
        bc_name = match.group(2)
        w_path = os.path.join(split_dir, name, "w_true.npy")
        if not os.path.exists(w_path):
            continue
        rows.append(
            {
                "sample_index": sample_index,
                "load_id": -1,
                "bc_name": bc_name,
                "reference_type": "external",
            }
        )
    return rows


def merge_rows(csv_rows, external_rows, reference_type):
    merged = {}
    if reference_type in ("all", "sine_projection", "levy_fd"):
        for row in csv_rows:
            if reference_type == "all" or row.get("reference_type") == reference_type:
                merged[(row["sample_index"], row["bc_name"])] = row
    if reference_type in ("all", "external"):
        for row in external_rows:
            merged[(row["sample_index"], row["bc_name"])] = row
    return [merged[key] for key in sorted(merged)]


def grouped_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["bc_name"], []).append(row)
    return {name: groups[name] for name in BC_ORDER if name in groups}


def write_summary(rows, out_path):
    groups = {"ALL": rows}
    groups.update(grouped_rows(rows))

    fieldnames = [
        "group",
        "count",
        "rel_l2_mean",
        "rel_l2_std",
        "rel_l2_median",
        "rel_l2_min",
        "rel_l2_max",
        "rel_l2_p95",
        "peak_ratio_mean",
        "peak_ratio_std",
        "peak_ratio_median",
        "peak_ratio_min",
        "peak_ratio_max",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for name, group in groups.items():
            rel = np.array([r["rel_l2"] for r in group], dtype=np.float64)
            peak_ratio = np.array([r["peak_ratio"] for r in group], dtype=np.float64)
            writer.writerow(
                {
                    "group": name,
                    "count": len(group),
                    "rel_l2_mean": np.mean(rel),
                    "rel_l2_std": np.std(rel),
                    "rel_l2_median": np.median(rel),
                    "rel_l2_min": np.min(rel),
                    "rel_l2_max": np.max(rel),
                    "rel_l2_p95": np.percentile(rel, 95),
                    "peak_ratio_mean": np.mean(peak_ratio),
                    "peak_ratio_std": np.std(peak_ratio),
                    "peak_ratio_median": np.median(peak_ratio),
                    "peak_ratio_min": np.min(peak_ratio),
                    "peak_ratio_max": np.max(peak_ratio),
                }
            )


def plot_rel_l2_boxplot(rows, out_path):
    groups = grouped_rows(rows)
    labels = list(groups.keys())
    values = [np.array([r["rel_l2"] for r in groups[label]], dtype=np.float64) for label in labels]

    fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=300)
    bp = ax.boxplot(
        values,
        labels=labels,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 1.4},
        whiskerprops={"color": "#374151", "linewidth": 1.0},
        capprops={"color": "#374151", "linewidth": 1.0},
    )
    for patch, label in zip(bp["boxes"], labels):
        patch.set_facecolor(BC_COLOR.get(label, "#64748b"))
        patch.set_alpha(0.22)
        patch.set_edgecolor("#1f2937")
        patch.set_linewidth(1.2)

    for idx, label in enumerate(labels, start=1):
        vals = values[idx - 1]
        jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(
            idx + jitter,
            vals,
            s=18,
            color=BC_COLOR.get(label, "#64748b"),
            edgecolor="#111827",
            linewidth=0.25,
            alpha=0.9,
            zorder=3,
        )

    ax.set_ylabel(r"Relative $L_2$ error")
    #ax.set_title("Available test references: error distribution")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_peak_scatter(rows, out_path):
    fig, ax = plt.subplots(figsize=(5.0, 4.2), dpi=300)

    true_all = np.array([r["true_peak"] for r in rows], dtype=np.float64)
    pred_all = np.array([r["pred_peak"] for r in rows], dtype=np.float64)
    vmin = min(np.min(true_all), np.min(pred_all))
    vmax = max(np.max(true_all), np.max(pred_all))
    pad = 0.06 * (vmax - vmin)

    for label, group in grouped_rows(rows).items():
        true_peak = np.array([r["true_peak"] for r in group], dtype=np.float64)
        pred_peak = np.array([r["pred_peak"] for r in group], dtype=np.float64)
        ax.scatter(
            true_peak,
            pred_peak,
            s=38,
            color=BC_COLOR.get(label, "#64748b"),
            edgecolor="#111827",
            linewidth=0.35,
            alpha=0.9,
            label=f"{label} (n={len(group)})",
        )

    ax.plot([vmin - pad, vmax + pad], [vmin - pad, vmax + pad], color="#111827", linewidth=1.0)
    ax.set_xlim(vmin - pad, vmax + pad)
    ax.set_ylim(vmin - pad, vmax + pad)
    ax.set_xlabel(r"Reference peak deflection $w_{\mathrm{peak}}^{\mathrm{ref}}$ (m)")
    ax.set_ylabel(r"Predicted peak deflection $\hat{w}_{\mathrm{peak}}$ (m)")
    #ax.set_title("Peak-response comparison")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def select_representatives(rows):
    sorted_rows = sorted(rows, key=lambda r: r["rel_l2"])
    return [
        ("Low error", sorted_rows[0]),
        ("Median error", sorted_rows[len(sorted_rows) // 2]),
        ("High error", sorted_rows[-1]),
    ]


def recompute_rows(
    rows,
    cfg,
    model,
    sensor_points,
    q_raw,
    u_branch,
    bc_all,
    load_ids,
    X_grid,
    Y_grid,
    trunk_input,
    trunk_tensor,
    reference_dir,
    split,
):
    recomputed = []
    for row in rows:
        i = row["sample_index"]
        bc_tuple = tuple(int(v) for v in bc_all[i])
        bc_name = BC_NAME_MAP.get(bc_tuple, str(bc_tuple))
        if bc_name != row["bc_name"]:
            continue

        w_true, reference_type = compute_reference(
            cfg=cfg,
            sensor_points=sensor_points,
            q_sensor=q_raw[i],
            X_grid=X_grid,
            Y_grid=Y_grid,
            bc_tuple=bc_tuple,
            reference_dir=reference_dir,
            split=split,
            i=i,
        )
        if w_true is None:
            continue

        w_pred = predict_one(
            model=model,
            trunk_tensor=trunk_tensor,
            trunk_input=trunk_input,
            u_branch=u_branch[i].astype(np.float32),
            bc=bc_all[i].astype(np.int32),
            grid_shape=X_grid.shape,
        )
        metrics = error_metrics(w_pred, w_true)
        updated = dict(row)
        updated.update(metrics)
        updated["sample_index"] = int(i)
        updated["load_id"] = int(load_ids[i])
        updated["bc_name"] = bc_name
        updated["reference_type"] = reference_type
        recomputed.append(updated)
    return recomputed


def bc_tuple_from_name(name):
    for bc_tuple, bc_name in BC_NAME_MAP.items():
        if bc_name == name:
            return bc_tuple
    raise ValueError(f"Unknown BC name: {name}")


def colorbar_scale(max_value):
    max_value = float(max(abs(max_value), 1e-15))
    exponent = int(np.floor(np.log10(max_value)))
    scale = 10.0 ** exponent
    return scale, exponent


def scaled_colorbar_label(name, exponent):
    if exponent == 0:
        return rf"{name} (m)"
    return rf"{name} ($\times 10^{{{exponent}}}\ \mathrm{{m}}$)"


def plot_representative_cases(cases, fields, X_grid, Y_grid, out_path):
    fig, axes = plt.subplots(
        len(cases),
        3,
        figsize=(9.4, 7.4),
        dpi=300,
        constrained_layout=True,
    )
    axes = np.atleast_2d(axes)

    for row_idx, (label, row) in enumerate(cases):
        w_true, w_pred = fields[row["sample_index"]]
        abs_err = np.abs(w_pred - w_true)
        deflection_vmax = max(np.max(np.abs(w_true)), np.max(np.abs(w_pred)), 1e-15)
        error_vmax = max(np.max(abs_err), 1e-15)
        deflection_levels = np.linspace(0.0, deflection_vmax, 33)
        error_levels = np.linspace(0.0, error_vmax, 33)

        panels = [
            (r"Reference ($w_{\mathrm{ref}}$)", w_true, "jet", deflection_levels),
            (r"Prediction ($\hat{w}$)", w_pred, "jet", deflection_levels),
            (
                r"Absolute error ($|w_{\mathrm{ref}}-\hat{w}|$)",
                abs_err,
                "magma",
                error_levels,
            ),
        ]

        contour_sets = []
        for col_idx, (title, data, cmap, levels) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            cf = ax.contourf(
                X_grid,
                Y_grid,
                data,
                levels=levels,
                cmap=cmap,
            )
            contour_sets.append(cf)
            ax.set_aspect("equal")
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_yticks([0.0, 0.5, 1.0])
            if row_idx == 0:
                ax.set_title(title)
            if col_idx == 0:
                row_marker = chr(ord("a") + row_idx)
                ax.set_ylabel(
                    f"({row_marker}) {label}: {row['bc_name']}\n"
                    rf"$\mathrm{{rel}}\ L_2={100.0 * row['rel_l2']:.2f}\%$"
                )

        cbar_deflection = fig.colorbar(
            contour_sets[1],
            ax=[axes[row_idx, 0], axes[row_idx, 1]],
            fraction=0.046,
            pad=0.03,
            #label="Deflection (m)",
        )
        cbar_error = fig.colorbar(
            contour_sets[2],
            ax=axes[row_idx, 2],
            fraction=0.046,
            pad=0.03,
            #label="Absolute error (m)",
        )
        for cbar in (cbar_deflection, cbar_error):
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-2, 2))
            cbar.formatter = formatter
            cbar.update_ticks()
            cbar.ax.yaxis.set_offset_position("left")
            cbar.ax.yaxis.get_offset_text().set_fontsize(8)

    #fig.suptitle("Representative predictions among available test references", y=0.995)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot all test samples with available reference solutions."
    )
    parser.add_argument("--run-dir", default="outputs_mixed_bc - best")
    parser.add_argument("--split", default="test")
    parser.add_argument("--weights", default="best_ref_weights")
    parser.add_argument("--reference-dir", default="comsol_reference/reference_fem")
    parser.add_argument(
        "--reference-type",
        default="all",
        choices=["all", "external", "sine_projection", "levy_fd"],
        help="Use all finite-reference rows or only a selected reference type.",
    )
    parser.add_argument("--grid-size", type=int, default=81)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(
        args.run_dir,
        "complete_test_evaluation",
        f"available_reference_plots_{args.reference_type}",
    )
    os.makedirs(out_dir, exist_ok=True)

    metric_path = os.path.join(
        args.run_dir,
        "complete_test_evaluation",
        f"{args.split}_per_sample_metrics.csv",
    )
    cfg = load_config(args.run_dir)
    branch_info = load_branch_input_info(args.run_dir)
    use_bem = infer_use_bem(branch_info, cfg)
    use_mixing = bool(getattr(cfg, "use_mixing", True))

    sensor_points = np.load(os.path.join(args.run_dir, "branch_sensor_points.npy"))
    q_raw = np.load(os.path.join(args.run_dir, f"q_{args.split}_raw.npy"))
    u_branch = np.load(os.path.join(args.run_dir, f"u_{args.split}_branch.npy"))
    bc_all = np.load(os.path.join(args.run_dir, f"bc_{args.split}.npy"))
    load_id_path = os.path.join(args.run_dir, f"{args.split}_load_id.npy")
    load_ids = (
        np.load(load_id_path)
        if os.path.exists(load_id_path)
        else np.arange(len(q_raw), dtype=np.int32)
    )

    X_grid, Y_grid, trunk_input = make_eval_grid(cfg.a, cfg.b, args.grid_size)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    model = build_model(
        cfg=cfg,
        branch_input_dim=u_branch.shape[1],
        use_bem=use_bem,
        use_mixing=use_mixing,
    )
    model.load_weights(os.path.join(args.run_dir, args.weights)).expect_partial()

    csv_rows = read_available_rows(metric_path, args.reference_type)
    external_rows = scan_external_reference_rows(args.reference_dir, args.split)
    rows = merge_rows(csv_rows, external_rows, args.reference_type)
    if not rows:
        raise RuntimeError(
            f"No available reference rows found from {metric_path} "
            f"or {args.reference_dir}."
        )

    rows = recompute_rows(
        rows=rows,
        cfg=cfg,
        model=model,
        sensor_points=sensor_points,
        q_raw=q_raw,
        u_branch=u_branch,
        bc_all=bc_all,
        load_ids=load_ids,
        X_grid=X_grid,
        Y_grid=Y_grid,
        trunk_input=trunk_input,
        trunk_tensor=trunk_tensor,
        reference_dir=args.reference_dir,
        split=args.split,
    )
    if not rows:
        raise RuntimeError("No references remained available after recomputation.")

    write_summary(rows, os.path.join(out_dir, "available_reference_summary.csv"))
    plot_rel_l2_boxplot(rows, os.path.join(out_dir, "available_reference_rel_l2_boxplot.png"))
    plot_peak_scatter(rows, os.path.join(out_dir, "available_reference_peak_scatter.png"))

    cases = select_representatives(rows)
    fields = {}
    for _, row in cases:
        i = row["sample_index"]
        bc_tuple = tuple(int(v) for v in bc_all[i])
        w_true, _ = compute_reference(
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
        if w_true is None:
            raise RuntimeError(f"Reference became unavailable for sample {i}.")

        w_pred = predict_one(
            model=model,
            trunk_tensor=trunk_tensor,
            trunk_input=trunk_input,
            u_branch=u_branch[i].astype(np.float32),
            bc=bc_all[i].astype(np.int32),
            grid_shape=X_grid.shape,
        )
        row.update(error_metrics(w_pred, w_true))
        fields[i] = (w_true, w_pred)

    plot_representative_cases(
        cases=cases,
        fields=fields,
        X_grid=X_grid,
        Y_grid=Y_grid,
        out_path=os.path.join(out_dir, "available_reference_representative_cases.png"),
    )

    print(f"Rows included: {len(rows)}")
    print(f"Saved plots to: {os.path.abspath(out_dir)}")
    print("Representative samples:")
    for label, row in cases:
        print(
            f"  {label}: {row['bc_name']} sample_{row['sample_index']:04d}, "
            f"rel_l2={row['rel_l2']:.6f}, peak_ratio={row['peak_ratio']:.6f}"
        )


if __name__ == "__main__":
    main()
