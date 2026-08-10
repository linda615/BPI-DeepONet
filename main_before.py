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

def main():
    cfg = Config()
    set_seed(cfg.seed)
    ensure_dir(cfg.save_dir)

    # --------------------------------------------------
    # 0) 相关长度分层设置
    # --------------------------------------------------
    l_values = cfg.l_values

    # 训练集：适当加强小相关长度样本
    train_l_ratios = cfg.train_l_ratios

    # 验证集和测试集：建议均匀分布，便于公平评价
    val_l_ratios = cfg.val_l_ratios

    test_l_ratios = cfg.test_l_ratios

  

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

    # --------------------------------------------------
    # 2) 分层生成 train / val / test 的原始物理载荷 q_raw
    #    注意：
    #    - q_raw 用于 PDE 残差
    #    - ls_* 用于分层采样和分相关长度评估
    # --------------------------------------------------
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
    # --------------------------------------------------
    
    # 2) 单源项测试：一阶正弦载荷
    # --------------------------------------------------
    # q_train_raw = generate_sine_load_data(
    #     num_samples=cfg.num_train_samples,
    #     points=pde_points_np,
    #     a=cfg.a,
    #     b=cfg.b,
    #     q0=1.0,
    #     m=1,
    #     n=1,
    # )

    # q_val_raw = generate_sine_load_data(
    #     num_samples=cfg.num_val_samples,
    #     points=pde_points_np,
    #     a=cfg.a,
    #     b=cfg.b,
    #     q0=1.0,
    #     m=1,
    #     n=1,
    # )

    # q_test_raw = generate_sine_load_data(
    #     num_samples=cfg.num_test_samples,
    #     points=pde_points_np,
    #     a=cfg.a,
    #     b=cfg.b,
    #     q0=1.0,
    #     m=1,
    #     n=1,
    # )
    
    # q_train_raw = generate_uniform_load_data(
    #     num_samples=cfg.num_train_samples,
    #     points=pde_points_np,
    #     q0=1.0,
    # )

    # q_val_raw = generate_uniform_load_data(
    #     num_samples=cfg.num_val_samples,
    #     points=pde_points_np,
    #     q0=1.0,
    # )

    # q_test_raw = generate_uniform_load_data(
    #     num_samples=cfg.num_test_samples,
    #     points=pde_points_np,
    #     q0=1.0,
    # )

    # ls_train = np.full((cfg.num_train_samples,), 0.8, dtype=np.float32)
    # ls_val = np.full((cfg.num_val_samples,), 0.8, dtype=np.float32)
    # ls_test = np.full((cfg.num_test_samples,), 0.8, dtype=np.float32)
    
    # --------------------------------------------------
    # 2) 两个源项测试：均布载荷 + 一阶正弦载荷
    #    label=-1.0: uniform q=1
    #    label=-2.0: sine q=sin(pi x)sin(pi y)
    # --------------------------------------------------
    # q_train_raw, ls_train = generate_uniform_sine_dataset(
    #     num_samples=cfg.num_train_samples,
    #     points=pde_points_np,
    #     cfg=cfg,
    # )

    # q_val_raw, ls_val = generate_uniform_sine_dataset(
    #     num_samples=cfg.num_val_samples,
    #     points=pde_points_np,
    #     cfg=cfg,
    # )

    # q_test_raw, ls_test = generate_uniform_sine_dataset(
    #     num_samples=cfg.num_test_samples,
    #     points=pde_points_np,
    #     cfg=cfg,
    # )
    
    # --------------------------------------------------
    # 2) 四个低阶源项训练：
    #    -1.0: uniform q=1
    #    -2.0: sine (1,1)
    #    -3.0: sine (2,1)
    #    -4.0: sine (1,2)
    # --------------------------------------------------
    # q_train_raw, ls_train = generate_four_low_order_load_dataset(
    #     num_samples=cfg.num_train_samples,
    #     points=pde_points_np,
    #     cfg=cfg,
    # )

    # q_val_raw, ls_val = generate_four_low_order_load_dataset(
    #     num_samples=cfg.num_val_samples,
    #     points=pde_points_np,
    #     cfg=cfg,
    # )

    # q_test_raw, ls_test = generate_four_low_order_load_dataset(
    #     num_samples=cfg.num_test_samples,
    #     points=pde_points_np,
    #     cfg=cfg,
    # )
    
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
    # 4) 只用训练集拟合归一化器
    #    branch 输入使用标准化后的载荷
    #    PDE 残差仍然使用 q_raw
    # --------------------------------------------------
    scaler = fit_u_normalizer(q_train_raw)

    u_train_branch = transform_u(scaler, q_train_raw).astype("float32")
    u_val_branch = transform_u(scaler, q_val_raw).astype("float32")
    u_test_branch = transform_u(scaler, q_test_raw).astype("float32")

    q_train_raw = q_train_raw.astype("float32")
    q_val_raw = q_val_raw.astype("float32")
    q_test_raw = q_test_raw.astype("float32")

    bc_train = bc_train.astype("int32")
    bc_val = bc_val.astype("int32")
    bc_test = bc_test.astype("int32")

    ls_train = ls_train.astype("float32")
    ls_val = ls_val.astype("float32")
    ls_test = ls_test.astype("float32")
    
    # 1. 保存配置
    with open(os.path.join(cfg.save_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=4, ensure_ascii=False)

    # 2. 保存训练时的点集
    np.save(os.path.join(cfg.save_dir, "branch_sensor_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "pde_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "bc_points.npy"), bc_points_np)

    # 3. 保存原始载荷数据
    np.save(os.path.join(cfg.save_dir, "q_train_raw.npy"), q_train_raw)
    np.save(os.path.join(cfg.save_dir, "q_val_raw.npy"), q_val_raw)
    np.save(os.path.join(cfg.save_dir, "q_test_raw.npy"), q_test_raw)

    np.save(os.path.join(cfg.save_dir, "ls_train.npy"), ls_train)
    np.save(os.path.join(cfg.save_dir, "ls_val.npy"), ls_val)
    np.save(os.path.join(cfg.save_dir, "ls_test.npy"), ls_test)
    
    save_normalizer(scaler, cfg.save_dir)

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
    # 7) Train-truth validation set
    #    单源项/小样本过拟合测试时，必须用训练源项本身做真值验证
    # --------------------------------------------------
    num_truth = min(cfg.num_truth_val_samples, cfg.num_train_samples)

    # 直接取训练源项，不从 val 里抽
    truth_idx = np.arange(num_truth)

    q_truth_val_raw = q_train_raw[truth_idx].copy()
    u_truth_val_branch = u_train_branch[truth_idx].copy()
    ls_truth_val = ls_train[truth_idx].copy()
    bc_truth_val = bc_train[truth_idx].copy()

    print_l_distribution("train_truth", ls_truth_val)

    # 固定评估网格
    m_truth = cfg.truth_val_grid_size

    xv = np.linspace(0, cfg.a, m_truth)
    yv = np.linspace(0, cfg.b, m_truth)

    X_truth, Y_truth = np.meshgrid(xv, yv)

    trunk_truth_input = np.vstack(
        [X_truth.ravel(), Y_truth.ravel()]
    ).T.astype(np.float32)

    # 预先计算训练源项对应的解析解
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