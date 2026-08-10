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
    generate_boundary_conditions_from_pool,
    build_tf_dataset,
)
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform
from training.trainer import(
    train_model,
    train_model_mixed_boundary
    ) 
from training.checkpoint import ensure_dir, save_normalizer
#from utils.normalizer import fit_u_normalizer, transform_u

from validation.truth_series import (
    solve_ssss_plate_series_from_regular_load,
    solve_opposite_ss_plate_by_levy_fd,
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


def expand_loads_with_bc_pool(
    q_raw_base,
    ls_base,
    bc_pool,
    shuffle=True,
    seed=1234,
):
    """
    Expand each load sample to all boundary conditions.

    Input:
        q_raw_base: (num_base_loads, num_sensors)
        ls_base:    (num_base_loads,)
        bc_pool:    list of boundary tuples

    Output:
        q_raw_aug:  (num_base_loads * num_bc, num_sensors)
        ls_aug:     (num_base_loads * num_bc,)
        bc_aug:     (num_base_loads * num_bc, 4)
        load_id_aug:(num_base_loads * num_bc,)
    """
    q_raw_base = np.asarray(q_raw_base, dtype=np.float32)
    ls_base = np.asarray(ls_base, dtype=np.float32)
    bc_pool = np.asarray(bc_pool, dtype=np.int32)

    num_base = q_raw_base.shape[0]
    num_bc = bc_pool.shape[0]

    # q_0 -> bc_1, bc_2, ..., bc_6
    # q_1 -> bc_1, bc_2, ..., bc_6
    q_raw_aug = np.repeat(q_raw_base, repeats=num_bc, axis=0)
    ls_aug = np.repeat(ls_base, repeats=num_bc, axis=0)

    bc_aug = np.tile(bc_pool, (num_base, 1))
    load_id_aug = np.repeat(np.arange(num_base), repeats=num_bc)

    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(q_raw_aug.shape[0])

        q_raw_aug = q_raw_aug[perm]
        ls_aug = ls_aug[perm]
        bc_aug = bc_aug[perm]
        load_id_aug = load_id_aug[perm]

    return (
        q_raw_aug.astype(np.float32),
        ls_aug.astype(np.float32),
        bc_aug.astype(np.int32),
        load_id_aug.astype(np.int32),
    )


def build_mixed_reference_validation_bundle(
    cfg,
    pde_points_np,
    q_val_raw,
    u_val_branch,
    bc_val,
    ls_val,
    val_load_id,
):
    """
    Build a reference validation bundle consistent with the final quantitative evaluation.

    Reference-supported cases:
        SSSS: sine-series / Navier reference
        SSCC: Levy-FD reference
        CCSS: Levy-FD reference

    The default setting uses load_id = 0--4 and the three reference-supported
    boundary conditions, giving 15 reference validation samples.
    """

    bc_name_to_tuple = {
        "SSSS": (0, 0, 0, 0),
        "SSCC": (0, 0, 1, 1),
        "CCSS": (1, 1, 0, 0),
    }

    ref_load_ids = list(getattr(cfg, "ref_val_load_ids", [0, 1, 2, 3, 4]))
    ref_bc_names = list(getattr(cfg, "ref_val_bc_names", ["SSSS", "SSCC", "CCSS"]))

    ref_bc_set = []
    for name in ref_bc_names:
        if name not in bc_name_to_tuple:
            raise ValueError(
                f"Unsupported reference BC name: {name}. "
                f"Supported names are {list(bc_name_to_tuple.keys())}."
            )
        ref_bc_set.append((bc_name_to_tuple[name], name))

    ref_indices = []
    ref_load_id_list = []
    ref_bc_name_list = []

    print("\nReference validation uses same-load reference-supported BC samples:")
    print("  ref_load_ids =", ref_load_ids)
    print("  ref_bc_names =", ref_bc_names)

    for load_id in ref_load_ids:
        for bc_tuple, bc_name in ref_bc_set:
            bc_arr = np.array(bc_tuple, dtype=np.int32)

            mask = np.logical_and(
                val_load_id == load_id,
                np.all(bc_val == bc_arr, axis=1),
            )
            idx = np.where(mask)[0]

            if len(idx) != 1:
                raise ValueError(
                    f"Expected exactly one validation sample for "
                    f"load_id={load_id}, bc={bc_name} {bc_tuple}, "
                    f"but found {len(idx)}."
                )

            sample_idx = int(idx[0])
            ref_indices.append(sample_idx)
            ref_load_id_list.append(int(load_id))
            ref_bc_name_list.append(bc_name)

            print(
                f"  load_id={load_id:03d} | "
                f"bc={bc_name} {bc_tuple} | "
                f"val_idx={sample_idx}"
            )

    ref_indices = np.array(ref_indices, dtype=np.int32)
    ref_load_id_arr = np.array(ref_load_id_list, dtype=np.int32)
    bc_name_ref = np.array(ref_bc_name_list)

    q_ref_val_raw = q_val_raw[ref_indices].copy()
    u_ref_val_branch = u_val_branch[ref_indices].copy()
    bc_ref_val = bc_val[ref_indices].copy()
    ls_ref_val = ls_val[ref_indices].copy()

    m_ref = cfg.truth_val_grid_size
    xv = np.linspace(0, cfg.a, m_ref)
    yv = np.linspace(0, cfg.b, m_ref)
    X_ref, Y_ref = np.meshgrid(xv, yv)

    trunk_ref_input = np.vstack([X_ref.ravel(), Y_ref.ravel()]).T.astype(np.float32)

    w_ref_val = []

    for i in range(len(ref_indices)):
        q_i = q_ref_val_raw[i]
        bc_i = tuple(int(x) for x in bc_ref_val[i])
        bc_name = bc_name_ref[i]

        if bc_i == (0, 0, 0, 0):
            w_true_i = solve_ssss_plate_series_from_regular_load(
                sensor_points=pde_points_np,
                q_sensor=q_i,
                X_eval=X_ref,
                Y_eval=Y_ref,
                a=cfg.a,
                b=cfg.b,
                D=cfg.D,
                num_terms=cfg.truth_val_num_terms,
            ).astype(np.float32)

        elif bc_i in [(0, 0, 1, 1), (1, 1, 0, 0)]:
            w_true_i = solve_opposite_ss_plate_by_levy_fd(
                sensor_points=pde_points_np,
                q_sensor=q_i,
                X_eval=X_ref,
                Y_eval=Y_ref,
                a=cfg.a,
                b=cfg.b,
                D=cfg.D,
                bc=bc_i,
                num_terms=getattr(cfg, "levy_num_terms", 9),
                num_ode_points=121,
                stencil_size=7,
            ).astype(np.float32)

        else:
            raise ValueError(
                f"Unsupported reference validation BC: {bc_name} {bc_i}"
            )

        w_ref_val.append(w_true_i)

    w_ref_val = np.stack(w_ref_val, axis=0)

    print("\nCheck reference solution scale:")
    for i in range(w_ref_val.shape[0]):
        w_i = w_ref_val[i]
        print(
            f"  ref sample {i:03d} | "
            f"load_id={int(ref_load_id_arr[i])} | "
            f"bc={bc_name_ref[i]} {tuple(int(x) for x in bc_ref_val[i])} | "
            f"val_idx={int(ref_indices[i])} | "
            f"w_min={np.min(w_i):.6e} | "
            f"w_max={np.max(w_i):.6e} | "
            f"w_peak={np.max(np.abs(w_i)):.6e} | "
            f"w_rms={np.sqrt(np.mean(w_i ** 2)):.6e}"
        )

    ref_val_bundle = {
        "u_branch": u_ref_val_branch,
        "q_raw": q_ref_val_raw,
        "bc": bc_ref_val,
        "ls": ls_ref_val,
        "load_id": ref_load_id_arr,
        "ref_indices": ref_indices,
        "bc_name": bc_name_ref,
        "X_eval": X_ref,
        "Y_eval": Y_ref,
        "trunk_input": trunk_ref_input,
        "w_true": w_ref_val,
    }

    return ref_val_bundle

def main():
    cfg = Config()
    set_seed(cfg.seed)
    ensure_dir(cfg.save_dir)

    # --------------------------------------------------
    # 1) Fixed sensor / PDE / boundary points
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
    # 2) Boundary-condition pool
    #    bc order: [bottom, top, left, right]
    #    0 = simply supported, 1 = clamped, 2 = free
    # --------------------------------------------------
    bc_pool = [
        (0, 0, 0, 0),  # SSSS
        (1, 1, 1, 1),  # CCCC
        (0, 1, 0, 1),  # SCSC
        (1, 0, 1, 0),  # CSCS
        (0, 0, 1, 1),  # SSCC
        (1, 1, 0, 0),  # CCSS
    ]
    num_bc_types = len(bc_pool)

    if cfg.num_train_samples % num_bc_types != 0:
        raise ValueError(
            f"cfg.num_train_samples={cfg.num_train_samples} must be divisible by {num_bc_types}."
        )
    if cfg.num_val_samples % num_bc_types != 0:
        raise ValueError(
            f"cfg.num_val_samples={cfg.num_val_samples} must be divisible by {num_bc_types}."
        )
    if cfg.num_test_samples % num_bc_types != 0:
        raise ValueError(
            f"cfg.num_test_samples={cfg.num_test_samples} must be divisible by {num_bc_types}."
        )

    num_train_base_loads = cfg.num_train_samples // num_bc_types
    num_val_base_loads = cfg.num_val_samples // num_bc_types
    num_test_base_loads = cfg.num_test_samples // num_bc_types

    print("\nSame-load multi-BC dataset:")
    print(f"  num_bc_types          = {num_bc_types}")
    print(f"  train base loads      = {num_train_base_loads}")
    print(f"  val base loads        = {num_val_base_loads}")
    print(f"  test base loads       = {num_test_base_loads}")
    print(f"  total train samples   = {num_train_base_loads * num_bc_types}")
    print(f"  total val samples     = {num_val_base_loads * num_bc_types}")
    print(f"  total test samples    = {num_test_base_loads * num_bc_types}")

    # ==================================================
    # 3) Generate base pure-GRF load samples
    #    Only generate base loads, then expand each load to all BCs.
    # ==================================================
    q_train_grf_base, _, ls_train_base = generate_load_data_stratified(
        cfg,
        num_samples=num_train_base_loads,
        sensor_points=pde_points_np,
        seed=cfg.train_seed,
        l_values=cfg.l_values,
        ratios=cfg.train_l_ratios,
        shuffle=True,
    )

    q_val_grf_base, _, ls_val_base = generate_load_data_stratified(
        cfg,
        num_samples=num_val_base_loads,
        sensor_points=pde_points_np,
        seed=cfg.val_seed,
        l_values=cfg.l_values,
        ratios=cfg.val_l_ratios,
        shuffle=True,
    )

    q_test_grf_base, _, ls_test_base = generate_load_data_stratified(
        cfg,
        num_samples=num_test_base_loads,
        sensor_points=pde_points_np,
        seed=cfg.test_seed,
        l_values=cfg.l_values,
        ratios=cfg.test_l_ratios,
        shuffle=True,
    )

    # ==================================================
    # 4) Convert pure GRF to background GRF load
    #    q(x,y) = q0 * [1 + alpha * g_tilde(x,y)]
    # ==================================================
    q0_bg = cfg.background_q0
    alpha_grf = cfg.background_alpha
    clip_positive = cfg.background_clip_positive

    q_train_base_raw, g_train_tilde = make_background_grf_load(
        q_train_grf_base,
        q0=q0_bg,
        alpha=alpha_grf,
        clip_positive=clip_positive,
    )

    q_val_base_raw, g_val_tilde = make_background_grf_load(
        q_val_grf_base,
        q0=q0_bg,
        alpha=alpha_grf,
        clip_positive=clip_positive,
    )

    q_test_base_raw, g_test_tilde = make_background_grf_load(
        q_test_grf_base,
        q0=q0_bg,
        alpha=alpha_grf,
        clip_positive=clip_positive,
    )

    # ==================================================
    # 5) Expand: same load x all BC types
    # ==================================================
    q_train_raw, ls_train, bc_train, train_load_id = expand_loads_with_bc_pool(
        q_raw_base=q_train_base_raw,
        ls_base=ls_train_base,
        bc_pool=bc_pool,
        shuffle=True,
        seed=cfg.train_seed + 1000,
    )

    q_val_raw, ls_val, bc_val, val_load_id = expand_loads_with_bc_pool(
        q_raw_base=q_val_base_raw,
        ls_base=ls_val_base,
        bc_pool=bc_pool,
        shuffle=True,
        seed=cfg.val_seed + 1000,
    )

    q_test_raw, ls_test, bc_test, test_load_id = expand_loads_with_bc_pool(
        q_raw_base=q_test_base_raw,
        ls_base=ls_test_base,
        bc_pool=bc_pool,
        shuffle=True,
        seed=cfg.test_seed + 1000,
    )

    print("\nExpanded same-load multi-BC data:")
    print(f"  q_train_raw shape = {q_train_raw.shape}")
    print(f"  bc_train shape    = {bc_train.shape}")
    print(f"  ls_train shape    = {ls_train.shape}")
    print(f"  train_load_id shape = {train_load_id.shape}")

    print("\nBoundary counts in training set:")
    for bc_tuple in bc_pool:
        bc_arr = np.array(bc_tuple, dtype=np.int32)
        count = int(np.sum(np.all(bc_train == bc_arr, axis=1)))
        print(f"  {bc_tuple}: {count}")

    print("\nTrain q statistics after expansion:")
    print(f"  min  = {np.min(q_train_raw):.6e}")
    print(f"  max  = {np.max(q_train_raw):.6e}")
    print(f"  mean = {np.mean(q_train_raw):.6e}")
    print(f"  std  = {np.std(q_train_raw):.6e}")
    print(f"  rms  = {np.sqrt(np.mean(q_train_raw ** 2)):.6e}")

    print("\nVal q statistics after expansion:")
    print(f"  min  = {np.min(q_val_raw):.6e}")
    print(f"  max  = {np.max(q_val_raw):.6e}")
    print(f"  mean = {np.mean(q_val_raw):.6e}")
    print(f"  std  = {np.std(q_val_raw):.6e}")
    print(f"  rms  = {np.sqrt(np.mean(q_val_raw ** 2)):.6e}")

    # --------------------------------------------------
    # 6) Branch input construction
    #    Use dimensionless physical load as Branch input.
    #    q_raw is still used as physical load in PDE residual.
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

    train_load_id = train_load_id.astype("int32")
    val_load_id = val_load_id.astype("int32")
    test_load_id = test_load_id.astype("int32")

    print("\nBranch input uses dimensionless physical load:")
    print("  u_branch = q_raw / q0")
    print(f"  q0 = {q0_bg}")
    print(f"  branch input dim = {u_train_branch.shape[1]}")

    # --------------------------------------------------
    # 7) Save essential experiment data
    # --------------------------------------------------
    with open(os.path.join(cfg.save_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=4, ensure_ascii=False)

    np.save(os.path.join(cfg.save_dir, "branch_sensor_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "pde_points.npy"), pde_points_np)
    np.save(os.path.join(cfg.save_dir, "bc_points.npy"), bc_points_np)

    np.save(os.path.join(cfg.save_dir, "q_train_raw.npy"), q_train_raw)
    np.save(os.path.join(cfg.save_dir, "q_val_raw.npy"), q_val_raw)
    np.save(os.path.join(cfg.save_dir, "q_test_raw.npy"), q_test_raw)

    np.save(os.path.join(cfg.save_dir, "u_train_branch.npy"), u_train_branch)
    np.save(os.path.join(cfg.save_dir, "u_val_branch.npy"), u_val_branch)
    np.save(os.path.join(cfg.save_dir, "u_test_branch.npy"), u_test_branch)

    np.save(os.path.join(cfg.save_dir, "bc_train.npy"), bc_train)
    np.save(os.path.join(cfg.save_dir, "bc_val.npy"), bc_val)
    np.save(os.path.join(cfg.save_dir, "bc_test.npy"), bc_test)

    np.save(os.path.join(cfg.save_dir, "ls_train.npy"), ls_train)
    np.save(os.path.join(cfg.save_dir, "ls_val.npy"), ls_val)
    np.save(os.path.join(cfg.save_dir, "ls_test.npy"), ls_test)

    np.save(os.path.join(cfg.save_dir, "train_load_id.npy"), train_load_id)
    np.save(os.path.join(cfg.save_dir, "val_load_id.npy"), val_load_id)
    np.save(os.path.join(cfg.save_dir, "test_load_id.npy"), test_load_id)

    branch_input_info = {
        "branch_input_type": "dimensionless_physical_load",
        "formula": "u_branch = q_raw / q0",
        "sensor_dim": int(pde_points_np.shape[0]),
        "extra_features": [],
        "branch_input_dim": int(u_train_branch.shape[1]),
        "q0_bg": float(q0_bg),
        "alpha_grf": float(alpha_grf),
        "same_load_multi_bc": True,
        "num_bc_types": int(num_bc_types),
        "bc_pool": [list(x) for x in bc_pool],
        "note": (
            "Each base load is paired with all BC types. "
            "q_raw is used for PDE residual; "
            "u_branch=q_raw/q0 is only used as neural-network input."
        ),
    }

    with open(os.path.join(cfg.save_dir, "branch_input_info.json"), "w", encoding="utf-8") as f:
        json.dump(branch_input_info, f, indent=4, ensure_ascii=False)

    # --------------------------------------------------
    # 8) Coordinates
    # --------------------------------------------------
    x_pde = tf.convert_to_tensor(pde_points_np, dtype=tf.float32)
    x_bc = tf.convert_to_tensor(bc_points_np, dtype=tf.float32)

    # --------------------------------------------------
    # 9) Build datasets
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

    train_bundle = {
        "u_branch": u_train_branch,
        "q_raw": q_train_raw,
        "bc": bc_train,
        "ls": ls_train,
        "load_id": train_load_id,
    }

    # --------------------------------------------------
    # 10) Reference validation set
    #     Use the same reference-supported cases as the final quantitative evaluation:
    #     load_id = 0--4 under SSSS, SSCC, and CCSS.
    # --------------------------------------------------
    ref_val_bundle = build_mixed_reference_validation_bundle(
        cfg=cfg,
        pde_points_np=pde_points_np,
        q_val_raw=q_val_raw,
        u_val_branch=u_val_branch,
        bc_val=bc_val,
        ls_val=ls_val,
        val_load_id=val_load_id,
    )
    

    # --------------------------------------------------
    # 11) Model
    # --------------------------------------------------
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
        # use_mixing=cfg.use_mixing,
        output_transform=output_transform,
    )

    dummy_u = tf.zeros((1, u_train_branch.shape[1]), dtype=tf.float32)
    dummy_x = tf.zeros((1, cfg.trunk_input_dim), dtype=tf.float32)
    dummy_bc = tf.zeros((1, 4), dtype=tf.int32)
    _ = model([dummy_u, dummy_x, dummy_bc], training=False)

    # --------------------------------------------------
    # 12) Train
    # --------------------------------------------------
    history = train_model_mixed_boundary(
        model=model,
        train_bundle=train_bundle,
        val_dataset=val_dataset,
        ref_val_bundle=ref_val_bundle,
        x_pde=x_pde,
        x_bc=x_bc,
        cfg=cfg,
    )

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
        "train_load_id": train_load_id,
        "val_load_id": val_load_id,
        "test_load_id": test_load_id,
    }



if __name__ == "__main__":
    main()