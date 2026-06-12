import tensorflow as tf
import numpy as np
import os
import json
from dataclasses import asdict

from config.default_config import Config
from data.dataset import (
    set_seed,
    make_rng,
    generate_sensor_points,
    generate_interior_points,
    generate_boundary_points,
    generate_sine_load_data,
    generate_uniform_load_data,
    generate_load_data_stratified,
    generate_fixed_boundary_conditions,
    build_tf_dataset,
)
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform
from training.trainer import train_model
from training.checkpoint import ensure_dir, save_normalizer
from utils.normalizer import fit_u_normalizer, transform_u

from validation.truth_series import (
    solve_ssss_plate_series_from_regular_load,
)

def print_l_distribution(name, ls):
    print(f"\n{name} corr-length distribution:")
    unique_ls = sorted(np.unique(np.round(ls, 2)))
    for l in unique_ls:
        count = np.sum(np.isclose(ls, l, atol=1e-6))
        print(f"  l={l:.2f}: {count}")


def make_stratified_truth_indices(ls, num_truth, l_values, seed):
    """
    从验证集中按相关长度分层抽取 truth validation 样本。
    要求 ls 中包含 l_values 里的离散相关长度。
    """
    rng = np.random.default_rng(seed)

    num_truth = min(num_truth, len(ls))
    num_levels = len(l_values)

    base = num_truth // num_levels
    remainder = num_truth - base * num_levels

    chosen_indices = []

    for i, l in enumerate(l_values):
        n_l = base + (1 if i < remainder else 0)

        layer_indices = np.where(np.isclose(ls, l, atol=1e-6))[0]

        if len(layer_indices) == 0:
            raise ValueError(f"No validation samples found for corr length l={l}")

        replace = len(layer_indices) < n_l

        chosen_l = rng.choice(
            layer_indices,
            size=n_l,
            replace=replace,
        )

        chosen_indices.append(chosen_l)

    truth_idx = np.concatenate(chosen_indices)
    rng.shuffle(truth_idx)

    return truth_idx


def generate_uniform_sine_dataset(num_samples, points, cfg):
    """
    生成两个典型源项：
    label = -1.0: uniform load q=1
    label = -2.0: sine load q=sin(pi x) sin(pi y)
    """
    if num_samples < 2:
        raise ValueError("For uniform+sine training, num_samples should be at least 2.")

    n_uniform = num_samples // 2
    n_sine = num_samples - n_uniform

    q_uniform = generate_uniform_load_data(
        num_samples=n_uniform,
        points=points,
        q0=1.0,
    )

    q_sine = generate_sine_load_data(
        num_samples=n_sine,
        points=points,
        a=cfg.a,
        b=cfg.b,
        q0=1.0,
        m=1,
        n=1,
    )

    q_all = np.concatenate([q_uniform, q_sine], axis=0).astype(np.float32)

    labels_uniform = np.full((n_uniform,), -1.0, dtype=np.float32)
    labels_sine = np.full((n_sine,), -2.0, dtype=np.float32)

    ls_all = np.concatenate([labels_uniform, labels_sine], axis=0).astype(np.float32)

    return q_all, ls_all


def generate_four_low_order_load_dataset(num_samples, points, cfg):
    """
    生成四个低阶确定性源项：
    -1.0: uniform q=1
    -2.0: sine (1,1)
    -3.0: sine (2,1)
    -4.0: sine (1,2)

    如果 num_samples=4，则每类一个；
    如果 num_samples 是 4 的倍数，则每类均匀重复。
    """
    source_specs = [
        ("uniform", -1.0, None),
        ("sine_11", -2.0, (1, 1)),
        ("sine_21", -3.0, (2, 1)),
        ("sine_12", -4.0, (1, 2)),
    ]

    num_sources = len(source_specs)

    if num_samples < num_sources:
        raise ValueError(
            f"num_samples={num_samples} is smaller than number of sources={num_sources}."
        )

    base = num_samples // num_sources
    remainder = num_samples - base * num_sources

    q_all = []
    ls_all = []

    for i, (name, label, mode) in enumerate(source_specs):
        n_i = base + (1 if i < remainder else 0)

        if name == "uniform":
            q_i = generate_uniform_load_data(
                num_samples=n_i,
                points=points,
                q0=1.0,
            )
        else:
            m, n = mode
            q_i = generate_sine_load_data(
                num_samples=n_i,
                points=points,
                a=cfg.a,
                b=cfg.b,
                q0=1.0,
                m=m,
                n=n,
            )

        label_i = np.full((n_i,), label, dtype=np.float32)

        q_all.append(q_i)
        ls_all.append(label_i)

    q_all = np.concatenate(q_all, axis=0).astype(np.float32)
    ls_all = np.concatenate(ls_all, axis=0).astype(np.float32)

    return q_all, ls_all


def make_background_grf_load(q_grf_raw, q0=1.0, alpha=0.2, eps=1e-8, clip_positive=False):
    """
    Convert pure GRF loads to background-pressure-plus-GRF-perturbation loads:

        q(x,y) = q0 * [1 + alpha * g_tilde(x,y)]

    q_grf_raw: shape (num_samples, num_sensors)
    """
    q_grf_raw = np.asarray(q_grf_raw, dtype=np.float32)

    mean = np.mean(q_grf_raw, axis=1, keepdims=True)
    std = np.std(q_grf_raw, axis=1, keepdims=True)

    g_tilde = (q_grf_raw - mean) / (std + eps)

    q_bg = q0 * (1.0 + alpha * g_tilde)

    if clip_positive:
        q_bg = np.maximum(q_bg, 0.0)

    return q_bg.astype(np.float32), g_tilde.astype(np.float32)

def build_branch_input_with_load_features(q_raw, q0_bg, alpha_grf):
    q_raw = q_raw.astype("float32")

    # 原来的归一化扰动输入
    u_branch = ((q_raw - q0_bg) / (q0_bg * alpha_grf)).astype("float32")

    # 通用载荷尺度特征
    q_mean = np.mean(q_raw, axis=1, keepdims=True)
    q_std = np.std(q_raw, axis=1, keepdims=True)
    q_rms = np.sqrt(np.mean(q_raw ** 2, axis=1, keepdims=True))

    q_mean_feat = ((q_mean - q0_bg) / (q0_bg * alpha_grf)).astype("float32")
    q_std_feat = (q_std / (q0_bg * alpha_grf)).astype("float32")
    q_rms_feat = (q_rms / q0_bg).astype("float32")

    return np.concatenate(
        [u_branch, q_mean_feat, q_std_feat, q_rms_feat],
        axis=1,
    ).astype("float32")

def main():
    cfg = Config()
    set_seed(cfg.seed)
    ensure_dir(cfg.save_dir)

    # --------------------------------------------------
    # 1) 固定一套 sensor_points，train / val / test 共用
    # --------------------------------------------------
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

    # ==================================================
    # 2) Generate pure GRF load samples
    # ==================================================
    q_train_grf_raw, _, ls_train = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_train_samples,
        sensor_points=pde_points_np,
        seed=cfg.train_seed,
        l_values=cfg.l_values,
        ratios=cfg.train_l_ratios,
        shuffle=True,
    )

    q_val_grf_raw, _, ls_val = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_val_samples,
        sensor_points=pde_points_np,
        seed=cfg.val_seed,
        l_values=cfg.l_values,
        ratios=cfg.val_l_ratios,
        shuffle=True,
    )

    q_test_grf_raw, _, ls_test = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_test_samples,
        sensor_points=pde_points_np,
        seed=cfg.test_seed,
        l_values=cfg.l_values,
        ratios=cfg.test_l_ratios,
        shuffle=True,
    )

    # ==================================================
    # 3) Convert pure GRF to background GRF load
    #    q(x,y) = q0 * [1 + alpha * g_tilde(x,y)]
    # ==================================================
    q0_bg = cfg.background_q0
    alpha_grf = cfg.background_alpha
    clip_positive = cfg.background_clip_positive

    q_train_raw, g_train_tilde = make_background_grf_load(
        q_train_grf_raw,
        q0=q0_bg,
        alpha=alpha_grf,
        clip_positive=clip_positive,
    )

    q_val_raw, g_val_tilde = make_background_grf_load(
        q_val_grf_raw,
        q0=q0_bg,
        alpha=alpha_grf,
        clip_positive=clip_positive,
    )

    q_test_raw, g_test_tilde = make_background_grf_load(
        q_test_grf_raw,
        q0=q0_bg,
        alpha=alpha_grf,
        clip_positive=clip_positive,
    )

    print("\nBackground GRF loads constructed:")
    print(f"  q0 = {q0_bg}")
    print(f"  alpha = {alpha_grf}")
    print("  q(x,y) = q0 * [1 + alpha * g_tilde(x,y)]")

    print("\nTrain q statistics:")
    print(f"  min  = {np.min(q_train_raw):.6e}")
    print(f"  max  = {np.max(q_train_raw):.6e}")
    print(f"  mean = {np.mean(q_train_raw):.6e}")
    print(f"  std  = {np.std(q_train_raw):.6e}")
    print(f"  rms  = {np.sqrt(np.mean(q_train_raw ** 2)):.6e}")

    print("\nVal q statistics:")
    print(f"  min  = {np.min(q_val_raw):.6e}")
    print(f"  max  = {np.max(q_val_raw):.6e}")
    print(f"  mean = {np.mean(q_val_raw):.6e}")
    print(f"  std  = {np.std(q_val_raw):.6e}")
    print(f"  rms  = {np.sqrt(np.mean(q_val_raw ** 2)):.6e}")
    
       
    # --------------------------------------------------
    # 3) 边界条件
    #    当前是固定四边简支 SSSS
    # --------------------------------------------------
    bc_train = generate_fixed_boundary_conditions(
        cfg.num_train_samples,
        bc=(0, 0, 0, 0),
    )

    bc_val = generate_fixed_boundary_conditions(
        cfg.num_val_samples,
        bc=(0, 0, 0, 0),
    )

    bc_test = generate_fixed_boundary_conditions(
        cfg.num_test_samples,
        bc=(0, 0, 0, 0),
    )



    # --------------------------------------------------
    # 4) Branch input construction
    #    Use dimensionless physical load as Branch input
    #
    #    Physical load:
    #        q_raw = q0 * [1 + alpha * g_tilde]
    #
    #    Branch input:
    #        u_branch = q_raw / q0
    #                 = 1 + alpha * g_tilde
    #
    #    Notes:
    #    - u_branch is only used as neural-network input.
    #    - q_raw is still used as the physical load in PDE residual.
    #    - Do NOT use u_branch in PDE loss or modal loss.
    # --------------------------------------------------
    q_train_raw = q_train_raw.astype("float32")
    q_val_raw = q_val_raw.astype("float32")
    q_test_raw = q_test_raw.astype("float32")

    u_train_branch = (q_train_raw / q0_bg).astype("float32")
    u_val_branch = (q_val_raw / q0_bg).astype("float32")
    u_test_branch = (q_test_raw / q0_bg).astype("float32")

    bc_train = bc_train.astype("int32")
    bc_val = bc_val.astype("int32")
    bc_test = bc_test.astype("int32")

    ls_train = ls_train.astype("float32")
    ls_val = ls_val.astype("float32")
    ls_test = ls_test.astype("float32")

    print("\nBranch input uses dimensionless physical load:")
    print("  u_branch = q_raw / q0")
    print(f"  q0 = {q0_bg}")
    print(f"  branch input dim = {u_train_branch.shape[1]}")

    print("\nu_train_branch statistics:")
    print(f"  min  = {np.min(u_train_branch):.6e}")
    print(f"  max  = {np.max(u_train_branch):.6e}")
    print(f"  mean = {np.mean(u_train_branch):.6e}")
    print(f"  std  = {np.std(u_train_branch):.6e}")

    print("\nu_val_branch statistics:")
    print(f"  min  = {np.min(u_val_branch):.6e}")
    print(f"  max  = {np.max(u_val_branch):.6e}")
    print(f"  mean = {np.mean(u_val_branch):.6e}")
    print(f"  std  = {np.std(u_val_branch):.6e}")

    
    
    # --------------------------------------------------
    # Save essential experiment data
    # --------------------------------------------------
    with open(os.path.join(cfg.save_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=4, ensure_ascii=False)

    # points
    np.save(os.path.join(cfg.save_dir, "branch_sensor_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "pde_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "bc_points.npy"), bc_points_np)

    # physical loads for PDE residual and evaluation
    np.save(os.path.join(cfg.save_dir, "q_train_raw.npy"), q_train_raw)
    np.save(os.path.join(cfg.save_dir, "q_val_raw.npy"), q_val_raw)
    np.save(os.path.join(cfg.save_dir, "q_test_raw.npy"), q_test_raw)

    # branch inputs
    np.save(os.path.join(cfg.save_dir, "u_train_branch.npy"), u_train_branch)
    np.save(os.path.join(cfg.save_dir, "u_val_branch.npy"), u_val_branch)
    np.save(os.path.join(cfg.save_dir, "u_test_branch.npy"), u_test_branch)

    # boundary codes
    np.save(os.path.join(cfg.save_dir, "bc_train.npy"), bc_train)
    np.save(os.path.join(cfg.save_dir, "bc_val.npy"), bc_val)
    np.save(os.path.join(cfg.save_dir, "bc_test.npy"), bc_test)

    # correlation lengths
    np.save(os.path.join(cfg.save_dir, "ls_train.npy"), ls_train)
    np.save(os.path.join(cfg.save_dir, "ls_val.npy"), ls_val)
    np.save(os.path.join(cfg.save_dir, "ls_test.npy"), ls_test)

    # simple description
    branch_input_info = {
        "branch_input_type": "normalized_load_plus_scale_features",
        "sensor_dim": int(pde_points_np.shape[0]),
        "extra_features": ["q_mean_feat", "q_std_feat", "q_rms_feat"],
        "branch_input_dim": int(u_train_branch.shape[1]),
        "q0_bg": float(q0_bg),
        "alpha_grf": float(alpha_grf),
        "note": "q_raw is used for PDE residual and modal loss; u_branch is only used as neural-network input."
    }

    with open(os.path.join(cfg.save_dir, "branch_input_info.json"), "w", encoding="utf-8") as f:
        json.dump(branch_input_info, f, indent=4, ensure_ascii=False)
        
    # --------------------------------------------------
    # 5) 坐标点
    # --------------------------------------------------
    x_pde = tf.convert_to_tensor(pde_points_np, dtype=tf.float32)
    x_bc = tf.convert_to_tensor(bc_points_np, dtype=tf.float32)

    # --------------------------------------------------
    # 6) 构建 val / test dataset
    #    train_dataset 保留，但训练时主要使用 train_bundle 分层采样
    # --------------------------------------------------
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

    # --------------------------------------------------
    # 6.1) 训练数据 bundle
    #      这个是分层 batch 训练真正使用的数据
    # --------------------------------------------------
    train_bundle = {
        "u_branch": u_train_branch,
        "q_raw": q_train_raw,
        "bc": bc_train,
        "ls": ls_train,
    }

    # --------------------------------------------------
    # 7) Truth validation set
    #    多源项背景 GRF 训练时，使用验证集源项做真值验证
    # --------------------------------------------------
    num_truth = min(cfg.num_truth_val_samples, cfg.num_val_samples)

    truth_idx = np.arange(num_truth)

    q_truth_val_raw = q_val_raw[truth_idx].copy()
    u_truth_val_branch = u_val_branch[truth_idx].copy()
    ls_truth_val = ls_val[truth_idx].copy()
    bc_truth_val = bc_val[truth_idx].copy()

    print_l_distribution("truth_val", ls_truth_val)

    # 固定评估网格
    m_truth = cfg.truth_val_grid_size

    xv = np.linspace(0, cfg.a, m_truth)
    yv = np.linspace(0, cfg.b, m_truth)

    X_truth, Y_truth = np.meshgrid(xv, yv)

    trunk_truth_input = np.vstack(
        [X_truth.ravel(), Y_truth.ravel()]
    ).T.astype(np.float32)

    # 预先计算验证源项对应的参考解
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

    w_truth_val = np.stack(w_truth_val, axis=0)

    truth_val_bundle = {
        "u_branch": u_truth_val_branch,
        "bc": bc_truth_val,
        "ls": ls_truth_val,
        "truth_idx": truth_idx,
        "X_eval": X_truth,
        "Y_eval": Y_truth,
        "trunk_input": trunk_truth_input,
        "w_true": w_truth_val,
    }

    # --------------------------------------------------
    # 8) 模型
    # --------------------------------------------------
    output_transform = (
        apply_boundary_output_transform
        if cfg.use_output_transform
        else None
    )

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

    # 先 build 一下模型，避免保存/加载权重时不稳定
    dummy_u = tf.zeros(
        (1, u_train_branch.shape[1]),
        dtype=tf.float32,
    )

    dummy_x = tf.zeros(
        (1, cfg.trunk_input_dim),
        dtype=tf.float32,
    )

    dummy_bc = tf.zeros(
        (1, 4),
        dtype=tf.int32,
    )

    _ = model(
        [dummy_u, dummy_x, dummy_bc],
        training=False,
    )

    # --------------------------------------------------
    # 9) 训练
    #    注意：这里传 train_bundle，而不是 train_dataset
    # --------------------------------------------------
    history = train_model(
        model=model,
        train_bundle=train_bundle,
        val_dataset=val_dataset,
        truth_val_bundle=truth_val_bundle,
        x_pde=x_pde,
        x_bc=x_bc,
        cfg=cfg,
    )

    # --------------------------------------------------
    # 10) 训练结束后再单独评估 test_dataset
    # --------------------------------------------------
    return {
        "history": history,
        "model": model,
        
        "x_pde": x_pde,
        "x_bc": x_bc,
        "pde_points_np": pde_points_np,
        "bc_points_np": bc_points_np,
        
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "test_dataset": test_dataset,

        "train_bundle": train_bundle,
        "truth_val_bundle": truth_val_bundle,

        "q_train_raw": q_train_raw,
        "q_val_raw": q_val_raw,
        "q_test_raw": q_test_raw,

        "ls_train": ls_train,
        "ls_val": ls_val,
        "ls_test": ls_test,

        "u_train_branch": u_train_branch,
        "u_val_branch": u_val_branch,
        "u_test_branch": u_test_branch,

        "bc_train": bc_train,
        "bc_val": bc_val,
        "bc_test": bc_test,
    }


if __name__ == "__main__":
    main()