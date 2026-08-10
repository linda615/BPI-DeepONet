import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from experiments.evaluate_saved_grf_multi_sample_SSSS import (
    build_model,
    infer_branch_mode,
    load_branch_input_info,
    load_config,
    make_branch_input,
    resolve_load_and_branch_input,
    sensor_values_to_regular_grid,
    solve_ssss_plate_series_from_regular_load,
)
from utils.normalizer import load_u_normalizer


def modal_coefficients(sensor_points, q_sensor, a, b, max_mode=8):
    xs, ys, q_grid = sensor_values_to_regular_grid(sensor_points, q_sensor)
    trapz = getattr(np, "trapezoid", np.trapz)
    coeffs = []
    for m in range(1, max_mode + 1):
        for n in range(1, max_mode + 1):
            basis = np.outer(
                np.sin(n * np.pi * ys / b),
                np.sin(m * np.pi * xs / a),
            )
            integral_x = trapz(q_grid * basis, x=xs, axis=1)
            integral_xy = trapz(integral_x, x=ys, axis=0)
            q_mn = 4.0 / (a * b) * integral_xy
            coeffs.append((m, n, float(q_mn), float(abs(q_mn))))
    coeffs.sort(key=lambda item: item[3], reverse=True)
    return coeffs


def relative_l2(a, b):
    return np.linalg.norm((a - b).ravel()) / (np.linalg.norm(b.ravel()) + 1e-12)


def main():
    parser = argparse.ArgumentParser(description="Inspect one SSSS GRF sample.")
    parser.add_argument("--save-dir", default="outputs_ssss_ls_0.8")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--sample-index", type=int, default=8)
    parser.add_argument("--weights", default="weights_epoch_4000")
    parser.add_argument("--grid-size", type=int, default=81)
    parser.add_argument("--load-mode", default="pure_grf")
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
    )
    parser.add_argument("--max-mode", type=int, default=8)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.save_dir)
    sensor_points = np.load(os.path.join(args.save_dir, "branch_sensor_points.npy")).astype(np.float32)
    q_raw = np.load(os.path.join(args.save_dir, f"q_{args.split}_raw.npy")).astype(np.float32)
    u_path = os.path.join(args.save_dir, f"u_{args.split}_branch.npy")
    u_all = np.load(u_path).astype(np.float32) if os.path.exists(u_path) else None

    branch_info = load_branch_input_info(args.save_dir)
    dst_feature_kind = str(branch_info.get("feature_kind", "Q"))
    normalizer_available = os.path.exists(os.path.join(args.save_dir, "u_normalizer.pkl"))
    branch_mode = args.branch_mode
    if branch_mode == "auto":
        branch_mode = infer_branch_mode(
            branch_info=branch_info,
            u_all_available=u_all is not None,
            normalizer_available=normalizer_available,
        )

    normalizer = None
    if branch_mode == "normalizer":
        normalizer = load_u_normalizer(os.path.join(args.save_dir, "u_normalizer.pkl"))

    q_sample = q_raw[args.sample_index]
    u_sample = u_all[args.sample_index] if u_all is not None else None
    q_phys, u_sensor = resolve_load_and_branch_input(
        q_sample=q_sample,
        u_all_sample=u_sample,
        cfg=cfg,
        load_mode=args.load_mode,
        branch_mode=branch_mode,
        normalizer=normalizer,
        sensor_points=sensor_points,
        dst_feature_kind=dst_feature_kind,
    )

    x = np.linspace(0.0, cfg.a, args.grid_size, dtype=np.float32)
    y = np.linspace(0.0, cfg.b, args.grid_size, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    trunk_input = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    w_true = solve_ssss_plate_series_from_regular_load(
        sensor_points=sensor_points,
        q_sensor=q_phys,
        X_eval=X,
        Y_eval=Y,
        a=cfg.a,
        b=cfg.b,
        D=cfg.D,
        num_terms=getattr(cfg, "truth_val_num_terms", 31),
    )

    branch_input_dim = u_all.shape[1] if u_all is not None else sensor_points.shape[0]
    model = build_model(cfg, num_sensors=branch_input_dim)
    model.load_weights(os.path.join(args.save_dir, args.weights)).expect_partial()

    branch_input = make_branch_input(u_sensor, trunk_input.shape[0])
    bc = tf.constant([[0, 0, 0, 0]] * trunk_input.shape[0], dtype=tf.int32)
    pred = model(
        [
            tf.convert_to_tensor(branch_input, dtype=tf.float32),
            trunk_tensor,
            bc,
        ],
        training=False,
    )
    w_pred = pred.numpy().reshape(X.shape)
    abs_err = np.abs(w_pred - w_true)

    true_norm = np.linalg.norm(w_true.ravel())
    pred_norm = np.linalg.norm(w_pred.ravel())
    corr = float(
        np.sum(w_true.ravel() * w_pred.ravel())
        / (true_norm * pred_norm + 1e-12)
    )
    rel = relative_l2(w_pred, w_true)

    q_x, q_y, q_grid = sensor_values_to_regular_grid(sensor_points, q_phys)
    coeffs = modal_coefficients(sensor_points, q_phys, cfg.a, cfg.b, args.max_mode)

    out_dir = args.out_dir or os.path.join(
        args.save_dir,
        f"inspect_{args.split}_sample_{args.sample_index:04d}_{args.weights}",
    )
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.2), dpi=300, constrained_layout=True)
    panels = [
        ("Load q", q_grid, q_x, q_y, "coolwarm"),
        ("Reference w", w_true, x, y, "viridis"),
        ("Prediction", w_pred, x, y, "viridis"),
        ("Absolute error", abs_err, x, y, "magma"),
    ]
    for ax, (title, data, xx, yy, cmap) in zip(axes, panels):
        Xp, Yp = np.meshgrid(xx, yy)
        cf = ax.contourf(Xp, Yp, data, levels=32, cmap=cmap)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(
        f"{args.split} sample {args.sample_index:04d}, {args.weights}: "
        f"relL2={rel:.4f}, corr={corr:.4f}"
    )
    fig.savefig(os.path.join(out_dir, "inspection.png"))
    plt.close(fig)

    report_path = os.path.join(out_dir, "inspection_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"split = {args.split}\n")
        f.write(f"sample_index = {args.sample_index}\n")
        f.write(f"weights = {args.weights}\n")
        f.write(f"load_mode = {args.load_mode}\n")
        f.write(f"branch_mode = {branch_mode} (requested: {args.branch_mode})\n")
        f.write(f"dst_feature_kind = {dst_feature_kind}\n\n")
        f.write(f"q_mean = {np.mean(q_phys):.8e}\n")
        f.write(f"q_std = {np.std(q_phys):.8e}\n")
        f.write(f"q_min = {np.min(q_phys):.8e}\n")
        f.write(f"q_max = {np.max(q_phys):.8e}\n")
        f.write(f"q_rms = {np.sqrt(np.mean(q_phys ** 2)):.8e}\n\n")
        f.write(f"rel_l2 = {rel:.8e}\n")
        f.write(f"corr = {corr:.8e}\n")
        f.write(f"true_peak = {np.max(np.abs(w_true)):.8e}\n")
        f.write(f"pred_peak = {np.max(np.abs(w_pred)):.8e}\n")
        f.write(f"peak_ratio = {np.max(np.abs(w_pred)) / (np.max(np.abs(w_true)) + 1e-12):.8e}\n")
        f.write(f"true_norm = {true_norm:.8e}\n")
        f.write(f"pred_norm = {pred_norm:.8e}\n\n")
        f.write("Dominant sine load modes |Q_mn|:\n")
        for m, n, q_mn, abs_q_mn in coeffs[:12]:
            f.write(f"  ({m}, {n}) Q_mn={q_mn:.8e}, |Q_mn|={abs_q_mn:.8e}\n")

    print("Saved inspection figure:", os.path.abspath(os.path.join(out_dir, "inspection.png")))
    print("Saved report:", os.path.abspath(report_path))
    print(f"rel_l2={rel:.6e}, corr={corr:.6e}")
    print("Top modes:", coeffs[:5])


if __name__ == "__main__":
    main()
