import json
import os
from dataclasses import asdict

import numpy as np
import tensorflow as tf

from config.default_config import Config
from data.dataset import (
    build_tf_dataset,
    generate_boundary_points,
    generate_fixed_boundary_conditions,
    generate_interior_points,
    generate_load_data_stratified,
    set_seed,
)
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform
from training.checkpoint import ensure_dir
from training.trainer import train_model
from validation.truth_series import solve_ssss_plate_series_from_regular_load


def _regular_grid_from_points(sensor_points, values):
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    xs = np.unique(np.round(sensor_points[:, 0], 12))
    ys = np.unique(np.round(sensor_points[:, 1], 12))
    nx = len(xs)
    ny = len(ys)

    if nx * ny != sensor_points.shape[0]:
        raise ValueError("DST branch input requires a regular tensor-product grid.")

    order = np.lexsort((sensor_points[:, 0], sensor_points[:, 1]))
    return xs, ys, values[order].reshape(ny, nx)


def _dst1_2d_unscaled(q_grid):
    try:
        from scipy.fft import dstn

        return dstn(q_grid, type=1, norm=None)
    except Exception:
        ny, nx = q_grid.shape
        y_idx = np.arange(1, ny + 1, dtype=np.float64)
        x_idx = np.arange(1, nx + 1, dtype=np.float64)
        n_modes = np.arange(1, ny + 1, dtype=np.float64)
        m_modes = np.arange(1, nx + 1, dtype=np.float64)

        sy = np.sin(np.pi * np.outer(n_modes, y_idx) / (ny + 1))
        sx = np.sin(np.pi * np.outer(m_modes, x_idx) / (nx + 1))
        return 4.0 * sy @ q_grid @ sx.T


def q_samples_to_sine_modal_branch(
    q_samples,
    sensor_points,
    a,
    b,
    D,
    feature_kind="Q",
):
    """
    Convert regular-grid load samples into SSSS sine modal branch inputs.

    The returned vector keeps the original dimension. For a 32 x 32 load grid,
    the branch input is a 1024-dimensional vector ordered as
    [Q_11, Q_12, ..., Q_1N, Q_21, Q_22, ...].

    feature_kind:
        "Q": use load modal coefficients Q_mn.
        "W": use plate-response modal coefficients
             Q_mn / [D*pi^4*((m/a)^2 + (n/b)^2)^2].
    """
    q_samples = np.asarray(q_samples, dtype=np.float64)
    xs, ys, _ = _regular_grid_from_points(sensor_points, q_samples[0])
    nx = len(xs)
    ny = len(ys)

    if nx != ny:
        raise ValueError(f"Expected a square modal grid, got nx={nx}, ny={ny}.")

    modal_vectors = []
    scale_to_continuous_qmn = 1.0 / ((nx + 1) * (ny + 1))

    m = np.arange(1, nx + 1, dtype=np.float64)[:, None]
    n = np.arange(1, ny + 1, dtype=np.float64)[None, :]
    modal_stiffness = D * np.pi**4 * ((m / a) ** 2 + (n / b) ** 2) ** 2

    for q_sample in q_samples:
        _, _, q_grid = _regular_grid_from_points(sensor_points, q_sample)

        # scipy dstn returns coefficients in (n, m) order for q_grid(y, x).
        q_nm_unscaled = _dst1_2d_unscaled(q_grid)
        q_mn = (scale_to_continuous_qmn * q_nm_unscaled).T

        if feature_kind.upper() == "Q":
            modal = q_mn
        elif feature_kind.upper() == "W":
            modal = q_mn / modal_stiffness
        else:
            raise ValueError(f"Unknown feature_kind: {feature_kind}")

        modal_vectors.append(modal.reshape(-1))

    return np.asarray(modal_vectors, dtype=np.float32)


def print_l_distribution(name, ls):
    print(f"\n{name} corr-length distribution:")
    unique_ls = sorted(np.unique(np.round(ls, 2)))
    for l_value in unique_ls:
        count = np.sum(np.isclose(ls, l_value, atol=1e-6))
        print(f"  l={l_value:.2f}: {count}")


def build_truth_val_bundle(cfg, pde_points_np, q_val_raw, u_val_branch, ls_val, bc_val):
    num_truth = min(cfg.num_truth_val_samples, cfg.num_val_samples)
    truth_idx = np.arange(num_truth)

    q_truth_val_raw = q_val_raw[truth_idx].copy()
    u_truth_val_branch = u_val_branch[truth_idx].copy()
    ls_truth_val = ls_val[truth_idx].copy()
    bc_truth_val = bc_val[truth_idx].copy()

    print_l_distribution("val_truth", ls_truth_val)

    m_truth = cfg.truth_val_grid_size
    xv = np.linspace(0, cfg.a, m_truth)
    yv = np.linspace(0, cfg.b, m_truth)
    X_truth, Y_truth = np.meshgrid(xv, yv)
    trunk_truth_input = np.vstack([X_truth.ravel(), Y_truth.ravel()]).T.astype(np.float32)

    w_truth_val = []
    for i in range(num_truth):
        w_true_i = solve_ssss_plate_series_from_regular_load(
            sensor_points=pde_points_np,
            q_sensor=q_truth_val_raw[i],
            X_eval=X_truth,
            Y_eval=Y_truth,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            num_terms=cfg.truth_val_num_terms,
        )
        w_truth_val.append(w_true_i.astype(np.float32))

    return {
        "u_branch": u_truth_val_branch,
        "bc": bc_truth_val,
        "ls": ls_truth_val,
        "truth_idx": truth_idx,
        "X_eval": X_truth,
        "Y_eval": Y_truth,
        "trunk_input": trunk_truth_input,
        "w_true": np.stack(w_truth_val, axis=0),
    }


def main():
    cfg = Config()
    cfg.save_dir = "outputs_ssss_dst_ls_0.8"

    # Keep the branch input dimension unchanged: 32 x 32 -> 1024 modal features.
    modal_feature_kind = "Q"

    set_seed(cfg.seed)
    ensure_dir(cfg.save_dir)

    l_values = list(getattr(cfg, "l_values", [0.8]))
    train_l_ratios = list(getattr(cfg, "train_l_ratios", [1]))
    val_l_ratios = list(getattr(cfg, "val_l_ratios", [1]))
    test_l_ratios = list(getattr(cfg, "test_l_ratios", [1]))

    pde_points_np = generate_interior_points(
        a=cfg.a,
        b=cfg.b,
        num_points_per_axis=cfg.num_points_per_axis,
    )
    bc_points_np = generate_boundary_points(
        a=cfg.a,
        b=cfg.b,
        num_points_per_edge=cfg.num_points_per_axis,
    )

    q_train_raw, _, ls_train = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_train_samples,
        sensor_points=pde_points_np,
        seed=cfg.train_seed,
        l_values=l_values,
        ratios=train_l_ratios,
        shuffle=True,
    )
    q_val_raw, _, ls_val = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_val_samples,
        sensor_points=pde_points_np,
        seed=cfg.val_seed,
        l_values=l_values,
        ratios=val_l_ratios,
        shuffle=True,
    )
    q_test_raw, _, ls_test = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_test_samples,
        sensor_points=pde_points_np,
        seed=cfg.test_seed,
        l_values=l_values,
        ratios=test_l_ratios,
        shuffle=True,
    )

    bc_train = generate_fixed_boundary_conditions(cfg.num_train_samples, bc=(0, 0, 0, 0))
    bc_val = generate_fixed_boundary_conditions(cfg.num_val_samples, bc=(0, 0, 0, 0))
    bc_test = generate_fixed_boundary_conditions(cfg.num_test_samples, bc=(0, 0, 0, 0))

    u_train_branch = q_samples_to_sine_modal_branch(
        q_train_raw,
        sensor_points=pde_points_np,
        a=cfg.a,
        b=cfg.b,
        D=cfg.D,
        feature_kind=modal_feature_kind,
    )
    u_val_branch = q_samples_to_sine_modal_branch(
        q_val_raw,
        sensor_points=pde_points_np,
        a=cfg.a,
        b=cfg.b,
        D=cfg.D,
        feature_kind=modal_feature_kind,
    )
    u_test_branch = q_samples_to_sine_modal_branch(
        q_test_raw,
        sensor_points=pde_points_np,
        a=cfg.a,
        b=cfg.b,
        D=cfg.D,
        feature_kind=modal_feature_kind,
    )

    q_train_raw = q_train_raw.astype("float32")
    q_val_raw = q_val_raw.astype("float32")
    q_test_raw = q_test_raw.astype("float32")
    bc_train = bc_train.astype("int32")
    bc_val = bc_val.astype("int32")
    bc_test = bc_test.astype("int32")
    ls_train = ls_train.astype("float32")
    ls_val = ls_val.astype("float32")
    ls_test = ls_test.astype("float32")

    print("\nSSSS DST modal branch input:")
    print(f"  feature_kind = {modal_feature_kind}")
    print("  u_branch order = [Q_11, Q_12, ..., Q_1N, Q_21, Q_22, ...]")
    print(f"  u_train_branch shape = {u_train_branch.shape}")
    print(f"  q_train_raw shape = {q_train_raw.shape}")

    with open(os.path.join(cfg.save_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=4, ensure_ascii=False)

    branch_info = {
        "branch_input_type": "ssss_sine_modal_coefficients",
        "formula": "u_branch = DST-I(q_raw) scaled to continuous Q_mn",
        "feature_kind": modal_feature_kind,
        "sensor_dim": int(q_train_raw.shape[1]),
        "branch_input_dim": int(u_train_branch.shape[1]),
        "order": "[Q_11, Q_12, ..., Q_1N, Q_21, Q_22, ...]",
        "note": "q_raw remains the physical load for PDE residual and truth solution.",
    }
    with open(os.path.join(cfg.save_dir, "branch_input_info.json"), "w", encoding="utf-8") as f:
        json.dump(branch_info, f, indent=4, ensure_ascii=False)

    np.save(os.path.join(cfg.save_dir, "branch_sensor_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "pde_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "bc_points.npy"), bc_points_np)

    np.save(os.path.join(cfg.save_dir, "q_train_raw.npy"), q_train_raw)
    np.save(os.path.join(cfg.save_dir, "q_val_raw.npy"), q_val_raw)
    np.save(os.path.join(cfg.save_dir, "q_test_raw.npy"), q_test_raw)
    np.save(os.path.join(cfg.save_dir, "u_train_branch.npy"), u_train_branch)
    np.save(os.path.join(cfg.save_dir, "u_val_branch.npy"), u_val_branch)
    np.save(os.path.join(cfg.save_dir, "u_test_branch.npy"), u_test_branch)
    np.save(os.path.join(cfg.save_dir, "ls_train.npy"), ls_train)
    np.save(os.path.join(cfg.save_dir, "ls_val.npy"), ls_val)
    np.save(os.path.join(cfg.save_dir, "ls_test.npy"), ls_test)

    x_pde = tf.convert_to_tensor(pde_points_np, dtype=tf.float32)
    x_bc = tf.convert_to_tensor(bc_points_np, dtype=tf.float32)

    train_dataset = build_tf_dataset(
        u_branch=u_train_branch,
        q_raw=q_train_raw,
        bc_train=bc_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        repeat=True,
    )
    val_dataset = build_tf_dataset(
        u_branch=u_val_branch,
        q_raw=q_val_raw,
        bc_train=bc_val,
        batch_size=cfg.batch_size,
        shuffle=False,
        repeat=False,
    )
    test_dataset = build_tf_dataset(
        u_branch=u_test_branch,
        q_raw=q_test_raw,
        bc_train=bc_test,
        batch_size=cfg.batch_size,
        shuffle=False,
        repeat=False,
    )
    _ = train_dataset, test_dataset

    train_bundle = {
        "u_branch": u_train_branch,
        "q_raw": q_train_raw,
        "bc": bc_train,
        "ls": ls_train,
    }
    truth_val_bundle = build_truth_val_bundle(
        cfg=cfg,
        pde_points_np=pde_points_np,
        q_val_raw=q_val_raw,
        u_val_branch=u_val_branch,
        ls_val=ls_val,
        bc_val=bc_val,
    )

    output_transform = apply_boundary_output_transform if cfg.use_output_transform else None
    model = DeepONetBoundary(
        branch_input_dim=u_train_branch.shape[1],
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

    dummy_u = tf.zeros((1, u_train_branch.shape[1]), dtype=tf.float32)
    dummy_x = tf.zeros((1, cfg.trunk_input_dim), dtype=tf.float32)
    dummy_bc = tf.zeros((1, 4), dtype=tf.int32)
    _ = model([dummy_u, dummy_x, dummy_bc], training=False)

    history = train_model(
        model=model,
        train_bundle=train_bundle,
        val_dataset=val_dataset,
        truth_val_bundle=truth_val_bundle,
        x_pde=x_pde,
        x_bc=x_bc,
        cfg=cfg,
    )

    return {
        "history": history,
        "model": model,
        "q_train_raw": q_train_raw,
        "q_val_raw": q_val_raw,
        "q_test_raw": q_test_raw,
        "u_train_branch": u_train_branch,
        "u_val_branch": u_val_branch,
        "u_test_branch": u_test_branch,
    }


if __name__ == "__main__":
    main()
