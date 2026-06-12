import numpy as np
import tensorflow as tf
from .grf_generator import generate_rff_grf
import copy

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)

def make_rng(seed=None):
    return np.random.default_rng(seed)


def generate_sensor_points(a, b, num_points_per_axis, corner_radius, corner_m, rng=None):
    if rng is None:
        rng = make_rng()

    x = np.linspace(0, a, num_points_per_axis)
    y = np.linspace(0, b, num_points_per_axis)
    X, Y = np.meshgrid(x, y)
    base_points = np.vstack((X.ravel(), Y.ravel())).T

    corner_coords = np.array([
        [0.0, 0.0],
        [0.0, b],
        [a, 0.0],
        [a, b],
    ])

    corner_points = []
    for cx, cy in corner_coords:
        dense_x = rng.uniform(cx - corner_radius, cx + corner_radius, corner_m)
        dense_y = rng.uniform(cy - corner_radius, cy + corner_radius, corner_m)

        dense_x = np.clip(dense_x, 0.0, a)
        dense_y = np.clip(dense_y, 0.0, b)

        corner_points.append(np.stack([dense_x, dense_y], axis=1))

    corner_points = np.vstack(corner_points) if len(corner_points) > 0 else np.empty((0, 2))
    all_points = np.vstack([base_points, corner_points])
    all_points = np.unique(all_points, axis=0)

    return all_points.astype(np.float32)

def generate_interior_points(a, b, num_points_per_axis):
    """
    生成内部 PDE collocation points，不包含边界点。
    """
    x = np.linspace(0.0, a, num_points_per_axis + 2)[1:-1]
    y = np.linspace(0.0, b, num_points_per_axis + 2)[1:-1]

    X, Y = np.meshgrid(x, y)

    points = np.vstack([X.ravel(), Y.ravel()]).T

    return points.astype(np.float32)

def generate_boundary_points(a, b, num_points_per_edge):
    x = np.linspace(0.0, a, num_points_per_edge)
    y = np.linspace(0.0, b, num_points_per_edge)

    bottom = np.stack([x, np.zeros_like(x)], axis=1)
    top = np.stack([x, b * np.ones_like(x)], axis=1)
    left = np.stack([np.zeros_like(y), y], axis=1)
    right = np.stack([a * np.ones_like(y), y], axis=1)

    points = np.vstack([bottom, top, left, right])
    points = np.unique(points, axis=0)

    return points.astype(np.float32)


def generate_uniform_load_data(num_samples, points, q0=1.0):
    """
    生成均布载荷 q(x,y)=q0
    points: (N, 2)
    return: q_samples, shape=(num_samples, N)
    """
    num_points = points.shape[0]
    q = q0 * np.ones((num_samples, num_points), dtype=np.float32)
    return q

def generate_sine_load_data(num_samples, points, a=1.0, b=1.0, q0=1.0, m=1, n=1):
    """
    生成正弦载荷：
    q(x,y)=q0 sin(m*pi*x/a) sin(n*pi*y/b)
    """
    x = points[:, 0]
    y = points[:, 1]

    q_base = q0 * np.sin(m * np.pi * x / a) * np.sin(n * np.pi * y / b)

    q = np.tile(q_base[None, :], (num_samples, 1)).astype(np.float32)

    return q


def generate_load_data(cfg, num_samples, sensor_points=None, seed=None):
    rng = make_rng(seed)

    if sensor_points is None:
        sensor_points = generate_sensor_points(
            a=cfg.a,
            b=cfg.b,
            num_points_per_axis=cfg.num_points_per_axis,
            corner_radius=cfg.corner_radius,
            corner_m=cfg.corner_m,
            rng=rng,
        )

    q_samples = []
    length_scales = []

    for _ in range(num_samples):
        #ls = rng.uniform(cfg.length_scale_min, cfg.length_scale_max)
        if hasattr(cfg, "fixed_l") and cfg.fixed_l is not None:
            ls = float(cfg.fixed_l)
        else:
            ls = rng.uniform(cfg.length_scale_min, cfg.length_scale_max)
        q = generate_rff_grf(
            sensor_points,
            length_scale=ls,
            num_samples=1,
            num_features=cfg.rff_features,
        )[0]
        q_samples.append(q)
        length_scales.append(ls)

    q_samples = np.array(q_samples, dtype=np.float32)
    length_scales = np.array(length_scales, dtype=np.float32)

    return (
        q_samples,         # shape: (num_samples, num_sensors)
        sensor_points,     # shape: (num_points, 2)
        length_scales,     # shape: (num_samples,)
    )


def compute_layer_counts(num_samples, ratios):
    """
    根据比例计算每个相关长度层的样本数。
    """
    ratios = np.array(ratios, dtype=np.float64)
    ratios = ratios / ratios.sum()

    counts = np.floor(num_samples * ratios).astype(int)

    # 补齐因为 floor 造成的样本数差异
    diff = num_samples - counts.sum()
    for i in range(diff):
        counts[i % len(counts)] += 1

    return counts


def generate_load_data_stratified(
    cfg,
    num_samples,
    sensor_points,
    seed,
    l_values,
    ratios=None,
    shuffle=True,
):
    """
    按相关长度分层生成载荷数据。
    """
    if ratios is None:
        ratios = [1.0 / len(l_values)] * len(l_values)

    counts = compute_layer_counts(num_samples, ratios)

    q_all = []
    ls_all = []

    for i, l in enumerate(l_values):
        n_l = counts[i]

        if n_l <= 0:
            continue

        cfg_l = copy.deepcopy(cfg)
        cfg_l.fixed_l = float(l)

        q_l, _, ls_l = generate_load_data(
            cfg_l,
            num_samples=n_l,
            sensor_points=sensor_points,
            seed=seed + 1000 * i,
        )

        # q_all.append(q_l)

        # # 为了避免 generate_load_data 内部返回的 ls 有误，这里直接强制记录当前层的 l
        # ls_all.append(np.full((n_l,), float(l), dtype=np.float32))
        if not np.allclose(ls_l, float(l), atol=1e-6):
            raise ValueError(
                f"Length scale mismatch: expected l={l}, "
                f"but got min={ls_l.min()}, max={ls_l.max()}"
            )

        q_all.append(q_l)
        ls_all.append(ls_l.astype(np.float32))

    q_all = np.concatenate(q_all, axis=0)
    ls_all = np.concatenate(ls_all, axis=0)

    if shuffle:
        rng = make_rng(seed + 9999)
        perm = rng.permutation(q_all.shape[0])
        q_all = q_all[perm]
        ls_all = ls_all[perm]

    return q_all, None, ls_all


def generate_train_val_test_data(cfg):
    # 1) 固定一套传感点，三套数据共用
    sensor_rng = make_rng(cfg.sensor_seed if hasattr(cfg, "sensor_seed") else 1234)

    sensor_points = generate_sensor_points(
        a=cfg.a,
        b=cfg.b,
        num_points_per_axis=cfg.num_points_per_axis,
        corner_radius=cfg.corner_radius,
        corner_m=cfg.corner_m,
        rng=sensor_rng,
    )

    # 2) 设置分层相关长度
    l_values = cfg.l_values

    # 训练集：适当增加小相关长度样本
    train_ratios = cfg.train_l_ratios

    # 验证集和测试集：建议均匀分布，方便公平评价
    val_ratios = cfg.val_l_ratios
    test_ratios = cfg.test_l_ratios

    # 3) 分层生成 train / val / test
    q_train, _, ls_train = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_train_samples,
        sensor_points=sensor_points,
        seed=cfg.train_seed if hasattr(cfg, "train_seed") else 2024,
        l_values=l_values,
        ratios=train_ratios,
        shuffle=True,
    )

    q_val, _, ls_val = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_val_samples,
        sensor_points=sensor_points,
        seed=cfg.val_seed if hasattr(cfg, "val_seed") else 2025,
        l_values=l_values,
        ratios=val_ratios,
        shuffle=True,
    )

    q_test, _, ls_test = generate_load_data_stratified(
        cfg,
        num_samples=cfg.num_test_samples,
        sensor_points=sensor_points,
        seed=cfg.test_seed if hasattr(cfg, "test_seed") else 2026,
        l_values=l_values,
        ratios=test_ratios,
        shuffle=True,
    )

    return {
        "sensor_points": sensor_points,

        "q_train": q_train,
        "ls_train": ls_train,

        "q_val": q_val,
        "ls_val": ls_val,

        "q_test": q_test,
        "ls_test": ls_test,
    }


def generate_random_boundary_conditions(num_samples, rng=None):
    if rng is None:
        rng = make_rng()

    bc_list = []
    while len(bc_list) < num_samples:
        bc = rng.integers(0, 3, size=4)
        if np.any(bc <= 1):
            bc_list.append(bc)
    return np.array(bc_list, dtype=np.int32)


def generate_fixed_boundary_conditions(num_samples, bc=(0, 0, 0, 0)):
    bc = np.array(bc, dtype=np.int32)
    return np.tile(bc, (num_samples, 1))


def generate_boundary_conditions_from_pool(
    num_samples,
    bc_pool,
    rng=None,
    balanced=True,
    shuffle=True,
):
    """
    Generate boundary-condition codes from a given pool.

    bc order:
        [bottom, top, left, right]

    bc type:
        0 = simply supported
        1 = clamped
        2 = free
    """
    if rng is None:
        rng = make_rng()

    bc_pool = np.array(bc_pool, dtype=np.int32)

    if balanced:
        num_types = len(bc_pool)
        reps = int(np.ceil(num_samples / num_types))
        bc_all = np.tile(bc_pool, (reps, 1))[:num_samples]

        if shuffle:
            rng.shuffle(bc_all)

        return bc_all.astype(np.int32)

    # random sampling with replacement
    idx = rng.choice(len(bc_pool), size=num_samples, replace=True)
    return bc_pool[idx].astype(np.int32)


def prepare_model_input(u_branch_batch, q_raw_batch, x_train, bc_batch):
    num_samples = tf.shape(u_branch_batch)[0]
    num_points = tf.shape(x_train)[0]

    u_branch_tiled = tf.repeat(u_branch_batch, repeats=num_points, axis=0)
    q_tiled = tf.reshape(q_raw_batch, (-1, 1))
    x_tiled = tf.tile(x_train, [num_samples, 1])
    bc_tiled = tf.repeat(bc_batch, repeats=num_points, axis=0)

    return u_branch_tiled, q_tiled, x_tiled, bc_tiled


def build_tf_dataset(u_branch, q_raw, bc_train, batch_size, shuffle=True, repeat=False):
    dataset = tf.data.Dataset.from_tensor_slices((u_branch, q_raw, bc_train))
    if shuffle:
        dataset = dataset.shuffle(buffer_size=max(batch_size * 10, 64))
    if repeat:
        dataset = dataset.repeat()
    dataset = dataset.batch(batch_size)
    return dataset