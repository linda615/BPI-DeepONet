import math
import os
import numpy as np
import tensorflow as tf

from physics.loss import compute_total_loss
from training.optimizer import build_optimizer
from training.checkpoint import save_loss_history, save_model_weights

from validation.truth_series import (
    relative_l2_error,
    rmse,
    predict_field_from_branch,
)


def make_train_step(model, optimizer, cfg, x_pde,x_bc):
    @tf.function
    def train_step(u_branch_batch, q_raw_batch, bc_batch):
        with tf.GradientTape() as tape:
            total_loss, pde_loss, bc_loss, modal_loss = compute_total_loss(
                model=model,
                data_tuple=(u_branch_batch, q_raw_batch, bc_batch, x_pde,x_bc),
                D=cfg.D,
                nu=cfg.nu,
                a=cfg.a,
                b=cfg.b,
                num_points_per_axis=cfg.num_points_per_axis,
                lambda_pde=cfg.lambda_pde,
                lambda_bc=cfg.lambda_bc,
                lambda_modal=cfg.lambda_modal,
                hard_bc=cfg.use_output_transform,
                normalize_loss=getattr(cfg, "normalize_loss", False),
                loss_q_scale=getattr(cfg, "loss_q_scale", getattr(cfg, "background_q0", 1.0)),
                loss_scale_eps=getattr(cfg, "loss_scale_eps", 1e-8),
                training=True,
            )

        grads = tape.gradient(total_loss, model.trainable_variables)

        # 过滤 None 梯度，避免某些变量暂时未参与计算时报错
        grads_and_vars = [
            (g, v)
            for g, v in zip(grads, model.trainable_variables)
            if g is not None
        ]
        grads, vars_ = zip(*grads_and_vars)

        grads, grad_norm = tf.clip_by_global_norm(grads, 1.0)
        
        optimizer.apply_gradients(zip(grads, vars_))

        return total_loss, pde_loss, bc_loss, modal_loss

    return train_step


def make_val_step(model, cfg, x_pde,x_bc):
    @tf.function
    def val_step(u_branch_batch, q_raw_batch, bc_batch):
        total_loss, pde_loss, bc_loss, modal_loss = compute_total_loss(
            model=model,
            data_tuple=(u_branch_batch, q_raw_batch, bc_batch, x_pde,x_bc),
            D=cfg.D,
            nu=cfg.nu,
            a=cfg.a,
            b=cfg.b,
            num_points_per_axis=cfg.num_points_per_axis,
            lambda_pde=cfg.lambda_pde,
            lambda_bc=cfg.lambda_bc,
            lambda_modal= cfg.lambda_modal,
            hard_bc=cfg.use_output_transform,
            normalize_loss=getattr(cfg, "normalize_loss", False),
            loss_q_scale=getattr(cfg, "loss_q_scale", getattr(cfg, "background_q0", 1.0)),
            loss_scale_eps=getattr(cfg, "loss_scale_eps", 1e-8),
            training=False,
        )

        return total_loss, pde_loss, bc_loss, modal_loss

    return val_step


def run_one_epoch(dataset, num_steps, step_fn):
    epoch_losses = []
    epoch_pde = []
    epoch_bc = []
    epoch_modal = []
    for u_branch_batch, q_raw_batch, bc_batch in dataset.take(num_steps):
        total_loss, pde_loss, bc_loss, modal_loss = step_fn(
            u_branch_batch,
            q_raw_batch,
            bc_batch,
        )

        epoch_losses.append(float(total_loss.numpy()))
        epoch_pde.append(float(pde_loss.numpy()))
        epoch_bc.append(float(bc_loss.numpy()))
        epoch_modal.append(float(modal_loss.numpy()))

    if len(epoch_losses) == 0:
        raise RuntimeError(
            "run_one_epoch received no batches. "
            "Please check num_steps, dataset size, and repeat settings."
        )

    return {
        "total": float(np.mean(epoch_losses)),
        "pde": float(np.mean(epoch_pde)),
        "bc": float(np.mean(epoch_bc)),
        "modal": float(np.mean(epoch_modal))
    }


def compute_layer_counts(batch_size, ratios):
    ratios = np.asarray(ratios, dtype=np.float64)

    if np.any(ratios < 0):
        raise ValueError("All stratified sampling ratios must be non-negative.")

    ratio_sum = ratios.sum()

    if ratio_sum <= 0:
        raise ValueError("The sum of stratified sampling ratios must be positive.")

    ratios = ratios / ratio_sum

    counts = np.floor(batch_size * ratios).astype(int)

    diff = batch_size - counts.sum()

    for i in range(diff):
        counts[i % len(counts)] += 1

    return counts


def stratified_batch_indices(ls_train, batch_size, l_values, ratios, rng):
    ls_train = np.asarray(ls_train).astype(np.float32)
    l_values = np.asarray(l_values, dtype=np.float32)

    if len(l_values) != len(ratios):
        raise ValueError(
            f"l_values and ratios must have the same length, "
            f"but got {len(l_values)} and {len(ratios)}."
        )

    counts = compute_layer_counts(batch_size, ratios)

    batch_indices = []

    for l, n_l in zip(l_values, counts):
        if n_l <= 0:
            continue

        layer_indices = np.where(np.isclose(ls_train, l, atol=1e-6))[0]

        if len(layer_indices) == 0:
            raise ValueError(
                f"No training samples found for corr length l={float(l):.2f}. "
                "Please check whether generate_load_data_stratified() really "
                "generated this length scale and whether ls_train is correct."
            )

        replace = len(layer_indices) < n_l

        chosen = rng.choice(
            layer_indices,
            size=n_l,
            replace=replace,
        )

        batch_indices.append(chosen)

    if len(batch_indices) == 0:
        raise RuntimeError(
            "No indices were sampled. Please check batch_size, l_values, and ratios."
        )

    batch_indices = np.concatenate(batch_indices)
    rng.shuffle(batch_indices)

    return batch_indices


def run_one_epoch_stratified(
    u_train,
    q_train,
    bc_train,
    ls_train,
    num_steps,
    batch_size,
    step_fn,
    l_values,
    ratios,
    seed,
):
    rng = np.random.default_rng(seed)

    total_list = []
    pde_list = []
    bc_list = []
    modal_list = []
    for _ in range(num_steps):
        idx = stratified_batch_indices(
            ls_train=ls_train,
            batch_size=batch_size,
            l_values=l_values,
            ratios=ratios,
            rng=rng,
        )

        u_batch = tf.convert_to_tensor(u_train[idx], dtype=tf.float32)
        q_batch = tf.convert_to_tensor(q_train[idx], dtype=tf.float32)
        bc_batch = tf.convert_to_tensor(bc_train[idx], dtype=tf.int32)

        total_loss, pde_loss, bc_loss, modal_loss = step_fn(
            u_batch,
            q_batch,
            bc_batch,
        )

        total_list.append(float(total_loss.numpy()))
        pde_list.append(float(pde_loss.numpy()))
        bc_list.append(float(bc_loss.numpy()))
        modal_list.append(float(modal_loss.numpy()))

    if len(total_list) == 0:
        raise RuntimeError(
            "run_one_epoch_stratified received no batches. "
            "Please check num_steps and batch_size."
        )

    return {
        "total": float(np.mean(total_list)),
        "pde": float(np.mean(pde_list)),
        "bc": float(np.mean(bc_list)),
        "modal": float(np.mean(modal_list)),
    }



def run_one_epoch_same_load_multibc(
    u_train,
    q_train,
    bc_train,
    ls_train,
    load_id_train,
    num_steps,
    batch_size,
    step_fn,
    seed=2024,
    bc_pool=None,
    shuffle_within_batch=True,
):
    """
    One epoch training with same-load multi-BC grouped batches.

    Each selected load_id contributes all boundary-condition samples.

    Example:
        batch_size = 6  -> one load_id × 6 BCs
        batch_size = 12 -> two load_ids × 6 BCs

    Required:
        load_id_train must identify which samples share the same load.
    """
    if bc_pool is None:
        bc_pool = [
            (0, 0, 0, 0),  # SSSS
            (1, 1, 1, 1),  # CCCC
            (0, 1, 0, 1),  # SCSC
            (1, 0, 1, 0),  # CSCS
            (0, 0, 1, 1),  # SSCC
            (1, 1, 0, 0),  # CCSS
        ]

    num_bc = len(bc_pool)

    if batch_size % num_bc != 0:
        raise ValueError(
            f"batch_size must be a multiple of {num_bc}, got {batch_size}."
        )

    num_loads_per_batch = batch_size // num_bc

    rng = np.random.default_rng(seed)

    u_train = np.asarray(u_train, dtype=np.float32)
    q_train = np.asarray(q_train, dtype=np.float32)
    bc_train = np.asarray(bc_train, dtype=np.int32)
    ls_train = np.asarray(ls_train, dtype=np.float32)
    load_id_train = np.asarray(load_id_train, dtype=np.int32)

    unique_load_ids = np.unique(load_id_train)

    # --------------------------------------------------
    # Build group index:
    #   load_id -> [index_SSSS, index_CCCC, ..., index_CCSS]
    # --------------------------------------------------
    load_to_indices = {}

    for load_id in unique_load_ids:
        indices = []

        for bc_tuple in bc_pool:
            bc_arr = np.array(bc_tuple, dtype=np.int32)

            idx = np.where(
                (load_id_train == load_id)
                & np.all(bc_train == bc_arr, axis=1)
            )[0]

            if len(idx) == 0:
                raise ValueError(
                    f"Missing sample for load_id={load_id}, bc={bc_tuple}."
                )

            indices.append(int(idx[0]))

        load_to_indices[int(load_id)] = indices

    valid_load_ids = np.array(list(load_to_indices.keys()), dtype=np.int32)

    # --------------------------------------------------
    # Metric accumulators
    # --------------------------------------------------
    total_sum = 0.0
    pde_sum = 0.0
    bc_sum = 0.0
    modal_sum = 0.0

    def to_float(x):
        if hasattr(x, "numpy"):
            return float(x.numpy())
        return float(x)

    for _ in range(num_steps):
        selected_load_ids = rng.choice(
            valid_load_ids,
            size=num_loads_per_batch,
            replace=(len(valid_load_ids) < num_loads_per_batch),
        )

        batch_indices = []

        for load_id in selected_load_ids:
            batch_indices.extend(load_to_indices[int(load_id)])

        batch_indices = np.array(batch_indices, dtype=np.int32)

        if shuffle_within_batch:
            rng.shuffle(batch_indices)

        u_batch = u_train[batch_indices]
        q_batch = q_train[batch_indices]
        bc_batch = bc_train[batch_indices]

        metrics = step_fn(u_batch, q_batch, bc_batch)

        if isinstance(metrics, dict):
            total_loss = metrics["total"]
            pde_loss = metrics["pde"]
            bc_loss = metrics["bc"]
            modal_loss = metrics.get("modal", 0.0)

        elif isinstance(metrics, (tuple, list)):
            if len(metrics) == 4:
                total_loss, pde_loss, bc_loss, modal_loss = metrics
            elif len(metrics) == 3:
                total_loss, pde_loss, bc_loss = metrics
                modal_loss = 0.0
            else:
                raise ValueError(
                    f"Unexpected step_fn return length: {len(metrics)}. "
                    "Expected 3 or 4 values."
                )
        else:
            raise TypeError(
                f"Unexpected step_fn return type: {type(metrics)}. "
                "Expected dict, tuple, or list."
            )

        total_sum += to_float(total_loss)
        pde_sum += to_float(pde_loss)
        bc_sum += to_float(bc_loss)
        modal_sum += to_float(modal_loss)

    return {
        "total": total_sum / num_steps,
        "pde": pde_sum / num_steps,
        "bc": bc_sum / num_steps,
        "modal": modal_sum / num_steps,
    }

def evaluate_truth_validation(model, truth_val_bundle, verbose=True):
    u_branch = truth_val_bundle["u_branch"]
    bc = truth_val_bundle["bc"]
    trunk_input = truth_val_bundle["trunk_input"]
    w_true = truth_val_bundle["w_true"]
    ls = truth_val_bundle["ls"]

    rel_list = []
    rmse_list = []

    true_peak_list = []
    pred_peak_list = []
    peak_ratio_list = []

    true_norm_list = []
    pred_norm_list = []
    norm_ratio_list = []

    true_rms_list = []
    pred_rms_list = []

    # 新增：空间相关性，用于识别整体翻符号或模态方向错误
    corr_list = []

    per_length = {}

    for i in range(len(u_branch)):
        w_pred_i = predict_field_from_branch(
            model=model,
            u_branch_vec=u_branch[i],
            trunk_input=trunk_input,
            bc_code=bc[i],
        )

        w_true_i = w_true[i]

        rel_i = relative_l2_error(w_pred_i, w_true_i)
        rmse_i = rmse(w_pred_i, w_true_i)

        # =========================
        # 幅值诊断指标
        # =========================
        true_peak_i = np.max(np.abs(w_true_i))
        pred_peak_i = np.max(np.abs(w_pred_i))
        peak_ratio_i = pred_peak_i / (true_peak_i + 1e-12)

        true_norm_i = np.linalg.norm(w_true_i.ravel())
        pred_norm_i = np.linalg.norm(w_pred_i.ravel())
        norm_ratio_i = pred_norm_i / (true_norm_i + 1e-12)

        true_rms_i = np.sqrt(np.mean(w_true_i ** 2))
        pred_rms_i = np.sqrt(np.mean(w_pred_i ** 2))

        # =========================
        # 空间相关性指标
        # corr_i 接近 1：形态同向且相似
        # corr_i 接近 0：形态相关性弱
        # corr_i 接近 -1：整体翻符号或模态方向相反
        # =========================
        w_true_flat = np.asarray(w_true_i, dtype=np.float64).ravel()
        w_pred_flat = np.asarray(w_pred_i, dtype=np.float64).ravel()

        true_norm_corr = np.linalg.norm(w_true_flat)
        pred_norm_corr = np.linalg.norm(w_pred_flat)

        corr_i = np.sum(w_true_flat * w_pred_flat) / (
            true_norm_corr * pred_norm_corr + 1e-12
        )

        rel_list.append(rel_i)
        rmse_list.append(rmse_i)

        true_peak_list.append(true_peak_i)
        pred_peak_list.append(pred_peak_i)
        peak_ratio_list.append(peak_ratio_i)

        true_norm_list.append(true_norm_i)
        pred_norm_list.append(pred_norm_i)
        norm_ratio_list.append(norm_ratio_i)

        true_rms_list.append(true_rms_i)
        pred_rms_list.append(pred_rms_i)

        corr_list.append(corr_i)

        ell = round(float(ls[i]), 2)

        per_length.setdefault(
            ell,
            {
                "rel": [],
                "rmse": [],
                "true_peak": [],
                "pred_peak": [],
                "peak_ratio": [],
                "true_norm": [],
                "pred_norm": [],
                "norm_ratio": [],
                "true_rms": [],
                "pred_rms": [],
                "corr": [],
            },
        )

        per_length[ell]["rel"].append(rel_i)
        per_length[ell]["rmse"].append(rmse_i)

        per_length[ell]["true_peak"].append(true_peak_i)
        per_length[ell]["pred_peak"].append(pred_peak_i)
        per_length[ell]["peak_ratio"].append(peak_ratio_i)

        per_length[ell]["true_norm"].append(true_norm_i)
        per_length[ell]["pred_norm"].append(pred_norm_i)
        per_length[ell]["norm_ratio"].append(norm_ratio_i)

        per_length[ell]["true_rms"].append(true_rms_i)
        per_length[ell]["pred_rms"].append(pred_rms_i)

        per_length[ell]["corr"].append(corr_i)

        if verbose:
            print(
                f"    [TruthDetail] sample={i:03d} | "
                f"l={ell:.2f} | "
                f"rel={rel_i:.6e} | "
                f"RMSE={rmse_i:.6e} | "
                f"true_peak={true_peak_i:.6e} | "
                f"pred_peak={pred_peak_i:.6e} | "
                f"peak_ratio={peak_ratio_i:.6e} | "
                f"true_norm={true_norm_i:.6e} | "
                f"pred_norm={pred_norm_i:.6e} | "
                f"norm_ratio={norm_ratio_i:.6e} | "
                f"true_rms={true_rms_i:.6e} | "
                f"pred_rms={pred_rms_i:.6e} | "
                f"corr={corr_i:.6e}"
            )

    summary = {
        "truth_relL2": float(np.nanmean(rel_list)),
        "truth_relL2_std": float(np.nanstd(rel_list)),
        "truth_RMSE": float(np.nanmean(rmse_list)),
        "truth_RMSE_std": float(np.nanstd(rmse_list)),

        # =========================
        # 幅值诊断：peak
        # =========================
        "truth_true_peak": float(np.nanmean(true_peak_list)),
        "truth_pred_peak": float(np.nanmean(pred_peak_list)),

        # 保留旧字段名，兼容原代码
        "truth_peak_ratio": float(np.nanmean(peak_ratio_list)),

        # 新字段名，更清楚
        "truth_peak_ratio_mean": float(np.nanmean(peak_ratio_list)),
        "truth_peak_ratio_std": float(np.nanstd(peak_ratio_list)),
        "truth_peak_ratio_min": float(np.nanmin(peak_ratio_list)),
        "truth_peak_ratio_max": float(np.nanmax(peak_ratio_list)),

        # =========================
        # 幅值诊断：norm
        # =========================
        "truth_true_norm": float(np.nanmean(true_norm_list)),
        "truth_pred_norm": float(np.nanmean(pred_norm_list)),

        # 保留旧字段名，兼容原代码
        "truth_norm_ratio": float(np.nanmean(norm_ratio_list)),

        # 新字段名，更清楚
        "truth_norm_ratio_mean": float(np.nanmean(norm_ratio_list)),
        "truth_norm_ratio_std": float(np.nanstd(norm_ratio_list)),
        "truth_norm_ratio_min": float(np.nanmin(norm_ratio_list)),
        "truth_norm_ratio_max": float(np.nanmax(norm_ratio_list)),

        # =========================
        # RMS
        # =========================
        "truth_true_rms": float(np.nanmean(true_rms_list)),
        "truth_pred_rms": float(np.nanmean(pred_rms_list)),

        # =========================
        # 相关性诊断
        # =========================
        "truth_corr_mean": float(np.nanmean(corr_list)),
        "truth_corr_std": float(np.nanstd(corr_list)),
        "truth_corr_min": float(np.nanmin(corr_list)),
        "truth_corr_max": float(np.nanmax(corr_list)),

        "per_length": {
            ell: {
                "rel_mean": float(np.nanmean(v["rel"])),
                "rel_std": float(np.nanstd(v["rel"])),

                "rmse_mean": float(np.nanmean(v["rmse"])),
                "rmse_std": float(np.nanstd(v["rmse"])),

                "true_peak_mean": float(np.nanmean(v["true_peak"])),
                "pred_peak_mean": float(np.nanmean(v["pred_peak"])),
                "peak_ratio_mean": float(np.nanmean(v["peak_ratio"])),
                "peak_ratio_std": float(np.nanstd(v["peak_ratio"])),
                "peak_ratio_min": float(np.nanmin(v["peak_ratio"])),
                "peak_ratio_max": float(np.nanmax(v["peak_ratio"])),

                "true_norm_mean": float(np.nanmean(v["true_norm"])),
                "pred_norm_mean": float(np.nanmean(v["pred_norm"])),
                "norm_ratio_mean": float(np.nanmean(v["norm_ratio"])),
                "norm_ratio_std": float(np.nanstd(v["norm_ratio"])),
                "norm_ratio_min": float(np.nanmin(v["norm_ratio"])),
                "norm_ratio_max": float(np.nanmax(v["norm_ratio"])),

                "true_rms_mean": float(np.nanmean(v["true_rms"])),
                "pred_rms_mean": float(np.nanmean(v["pred_rms"])),

                "corr_mean": float(np.nanmean(v["corr"])),
                "corr_std": float(np.nanstd(v["corr"])),
                "corr_min": float(np.nanmin(v["corr"])),
                "corr_max": float(np.nanmax(v["corr"])),

                "num_samples": len(v["rel"]),
            }
            for ell, v in sorted(per_length.items())
        },
    }

    return summary

def print_truth_per_length(per_length):
    print("  Per-length truth validation:")

    for ell, item in sorted(per_length.items()):
        print(
            f"    l={ell:.2f} | "
            f"rel={item['rel_mean']:.6e} ± {item['rel_std']:.6e} | "
            f"RMSE={item['rmse_mean']:.6e} ± {item['rmse_std']:.6e} | "
            f"n={item['num_samples']}"
        )


def train_model(
    model,
    train_bundle,
    val_dataset,
    truth_val_bundle,
    x_pde,
    x_bc,
    cfg,
):
    # --------------------------------------------------
    # 1) 读取 main.py 传入的分层训练数据
    # --------------------------------------------------
    required_keys = ["u_branch", "q_raw", "bc", "ls"]

    for key in required_keys:
        if key not in train_bundle:
            raise KeyError(
                f"train_bundle must contain key '{key}', "
                f"but got keys: {list(train_bundle.keys())}"
            )

    u_train = train_bundle["u_branch"]
    q_train = train_bundle["q_raw"]
    bc_train = train_bundle["bc"]
    ls_train = train_bundle["ls"]

    if not (
        len(u_train) == len(q_train) == len(bc_train) == len(ls_train)
    ):
        raise ValueError(
            "u_train, q_train, bc_train, and ls_train must have the same length. "
            f"Got len(u_train)={len(u_train)}, "
            f"len(q_train)={len(q_train)}, "
            f"len(bc_train)={len(bc_train)}, "
            f"len(ls_train)={len(ls_train)}."
        )

    num_train_samples = len(u_train)
    num_val_samples = getattr(cfg, "num_val_samples", None)

    num_train_steps = int(math.ceil(num_train_samples / cfg.batch_size))

    if num_val_samples is None:
        num_val_steps = int(math.ceil(cfg.num_val_samples / cfg.batch_size))
    else:
        num_val_steps = int(math.ceil(num_val_samples / cfg.batch_size))

    optimizer = build_optimizer(cfg, num_train_steps)

    train_step_fn = make_train_step(model, optimizer, cfg, x_pde,x_bc)
    val_step_fn = make_val_step(model, cfg, x_pde,x_bc)

    # --------------------------------------------------
    # 2) 训练记录
    # --------------------------------------------------
    history = {
        "train_total": [],
        "train_pde": [],
        "train_bc": [],
        "train_modal":[],

        "val_total": [],
        "val_pde": [],
        "val_bc": [],
        "val_modal":[], 

        "truth_relL2": [],
        "truth_relL2_std": [],
        "truth_RMSE": [],
        "truth_RMSE_std": [],
        "truth_score": [],
    }

    history["ref_score"] = []
    history["ref_rel_l2"] = []
    history["ref_rel_l2_std"] = []
    
    best_val = np.inf
    
    best_val_ckpt_path = os.path.join(
        cfg.save_dir,
        "best_residual_weights"
    )

    truth_best = np.inf
    best_truth_ckpt_path = os.path.join(
        cfg.save_dir,
        cfg.best_ckpt_name
    )
    truth_candidate_best = np.inf
    best_truth_candidate_ckpt_path = os.path.join(
        cfg.save_dir,
        "best_truth_candidate_weights"
    )
    
    ref_best = np.inf
    
    # --------------------------------------------------
    # 3) 分层相关长度与采样比例
    # --------------------------------------------------
    l_values = cfg.l_values

    stratified_ratios =cfg.stratified_ratios

    if len(l_values) != len(stratified_ratios):
        raise ValueError(
            "cfg.stratified_l_values and cfg.stratified_ratios must have "
            f"the same length, but got {len(l_values)} and {len(stratified_ratios)}."
        )

    # --------------------------------------------------
    # 4) 训练循环
    # --------------------------------------------------
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_one_epoch_stratified(
            u_train=u_train,
            q_train=q_train,
            bc_train=bc_train,
            ls_train=ls_train,
            num_steps=num_train_steps,
            batch_size=cfg.batch_size,
            step_fn=train_step_fn,
            l_values=l_values,
            ratios=stratified_ratios,
            seed=getattr(cfg, "train_seed", 2024) + epoch,
        )

        history["train_total"].append(train_metrics["total"])
        history["train_pde"].append(train_metrics["pde"])
        history["train_bc"].append(train_metrics["bc"])
        history["train_modal"].append(train_metrics["modal"])
        
        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:05d} | "
                f"Train Total: {train_metrics['total']:.6e} | "
                f"Train PDE: {train_metrics['pde']:.6e} | "
                f"Train BC: {train_metrics['bc']:.6e} | "
                f"Train Modal: {train_metrics['modal']:.6e}"
            )

        # --------------------------------------------------
        # 5) 残差验证
        # --------------------------------------------------
        if epoch % cfg.val_every == 0:
            val_metrics = run_one_epoch(
                dataset=val_dataset,
                num_steps=num_val_steps,
                step_fn=val_step_fn,
            )

            history["val_total"].append(val_metrics["total"])
            history["val_pde"].append(val_metrics["pde"])
            history["val_bc"].append(val_metrics["bc"])

            print(
                f"[Val {epoch:05d}] "
                f"Total: {val_metrics['total']:.6e} | "
                f"PDE: {val_metrics['pde']:.6e} | "
                f"BC: {val_metrics['bc']:.6e} |"
                f"Modal: {val_metrics['modal']:.6e}"
            )

            if cfg.save_best_by_val and val_metrics["total"] < best_val:
                best_val = val_metrics["total"]
                model.save_weights(best_val_ckpt_path)
                print(f"Saved best residual checkpoint: {best_val_ckpt_path}")

        # --------------------------------------------------
        # 6) 真值验证
        # --------------------------------------------------
        if epoch % cfg.truth_val_every == 0:
            truth_metrics = evaluate_truth_validation(
                model,
                truth_val_bundle,
            )

            rel_l2 = truth_metrics["truth_relL2"]
            rel_std = truth_metrics["truth_relL2_std"]
            rmse_value = truth_metrics["truth_RMSE"]
            rmse_std = truth_metrics["truth_RMSE_std"]
            corr_mean = truth_metrics["truth_corr_mean"]
            corr_min = truth_metrics["truth_corr_min"]
            peak_ratio_mean = truth_metrics["truth_peak_ratio_mean"]
            peak_ratio_max = truth_metrics["truth_peak_ratio_max"]
            peak_ratio_min = truth_metrics["truth_peak_ratio_min"]

            norm_ratio_mean = truth_metrics["truth_norm_ratio_mean"]
            norm_ratio_max = truth_metrics["truth_norm_ratio_max"]
            norm_ratio_min = truth_metrics["truth_norm_ratio_min"]
            # 惩罚不同相关长度/不同样本之间的波动
            truth_score = rel_l2 + 0.5 * rel_std
            # 惩罚平均相关性不足
            truth_score += max(0.0, 0.95 - corr_mean)

            # 惩罚最差样本相关性不足
            truth_score += max(0.0, 0.80 - corr_min)
            # 如果出现负相关，强惩罚，避免保存整体翻符号的 checkpoint
            if corr_min < 0.0:
                truth_score += 10.0
            history["truth_relL2"].append(rel_l2)
            history["truth_relL2_std"].append(rel_std)
            history["truth_RMSE"].append(rmse_value)
            history["truth_RMSE_std"].append(rmse_std)
            history["truth_score"].append(truth_score)

            print(
                f"[TruthVal {epoch:05d}] "
                f"relL2={rel_l2:.6e} | "
                f"std={rel_std:.6e} | "
                f"RMSE={rmse_value:.6e} | "
                f"RMSE_std={rmse_std:.6e} | "
                f"corr_mean={corr_mean:.6e} | "
                f"corr_min={corr_min:.6e} | "
                f"score={truth_score:.6e}"
            )

            print_truth_per_length(truth_metrics["per_length"])
            
            # =========================
            # 保存门槛
            # =========================
            is_truth_valid = (
                corr_min > 0.50 and
                corr_mean > 0.80 and
                rel_l2 < 2.0 and
                norm_ratio_max < 3.0 and
                peak_ratio_max < 3.0
            )

            # =========================
            # 打印具体是哪一项没过
            # =========================
            fail_reasons = []

            if corr_min <= 0.50:
                fail_reasons.append(f"corr_min={corr_min:.6e} <= 0.50")

            if corr_mean <= 0.80:
                fail_reasons.append(f"corr_mean={corr_mean:.6e} <= 0.80")

            if rel_l2 >= 2.0:
                fail_reasons.append(f"relL2={rel_l2:.6e} >= 2.0")

            if norm_ratio_max >= 3.0:
                fail_reasons.append(f"norm_ratio_max={norm_ratio_max:.6e} >= 3.0")

            if peak_ratio_max >= 3.0:
                fail_reasons.append(f"peak_ratio_max={peak_ratio_max:.6e} >= 3.0")


            # =========================
            # 1) 保存候选 best：不要求通过门槛
            #    用于后续分析，不作为最终模型
            # =========================
            if cfg.save_best_by_truth and truth_score < truth_candidate_best:
                truth_candidate_best = truth_score
                model.save_weights(best_truth_candidate_ckpt_path)
                print(
                    f"Saved best truth candidate checkpoint: "
                    f"{best_truth_candidate_ckpt_path} | "
                    f"candidate_score={truth_candidate_best:.6e}"
                )


            # =========================
            # 2) 保存正式 best：必须通过门槛
            # =========================
            if cfg.save_best_by_truth and is_truth_valid and truth_score < truth_best:
                truth_best = truth_score
                model.save_weights(best_truth_ckpt_path)
                print(
                    f"Saved best truth checkpoint: "
                    f"{best_truth_ckpt_path} | "
                    f"truth_best={truth_best:.6e}"
                )
            else:
                print(
                    f"Skip saving best_truth_weights: "
                    f"is_truth_valid={is_truth_valid} | "
                    f"score={truth_score:.6e} | "
                    f"truth_best={truth_best:.6e}"
                )

                if len(fail_reasons) > 0:
                    print("  Failed truth gate:")
                    for reason in fail_reasons:
                        print(f"    - {reason}")

               
        # --------------------------------------------------
        # 7) 周期性保存 checkpoint
        # --------------------------------------------------
        if epoch % cfg.save_every == 0:
            save_loss_history(
                history["train_total"],
                cfg.save_dir,
                epoch,
            )

            save_model_weights(
                model,
                cfg.save_dir,
                epoch,
            )

    save_loss_history(
        history["train_total"],
        cfg.save_dir,
        cfg.epochs,
    )

    save_model_weights(
        model,
        cfg.save_dir,
        cfg.epochs,
    )

    return history


def evaluate_reference_validation(model, ref_val_bundle, verbose=True):
    """
    Reference validation for mixed-boundary experiment.

    Supported reference samples:
        SSSS: Navier sine-series reference
        SSCC: Levy-type semi-analytical reference
        CCSS: Levy-type semi-analytical reference
    """
    u_branch = ref_val_bundle["u_branch"]
    bc_all = ref_val_bundle["bc"]
    ls_all = ref_val_bundle["ls"]
    trunk_input = ref_val_bundle["trunk_input"]
    w_true_all = ref_val_bundle["w_true"]
    bc_name_all = ref_val_bundle["bc_name"]

    num_samples = u_branch.shape[0]
    num_query = trunk_input.shape[0]

    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    rel_list = []
    rmse_list = []
    corr_list = []
    bc_name_list = []

    val_indices = ref_val_bundle.get("ref_indices", None)

    for i in range(num_samples):
        val_idx = int(val_indices[i]) if val_indices is not None else i

        u_i = u_branch[i].astype("float32")
        bc_i = bc_all[i].astype("int32")
        w_true = w_true_all[i]

        # 必须放在 print 之前
        ell = float(ls_all[i]) if ls_all is not None else np.nan

        branch_input = np.repeat(
            u_i[None, :],
            num_query,
            axis=0,
        ).astype("float32")

        bc_tiled = np.repeat(
            bc_i[None, :],
            num_query,
            axis=0,
        ).astype("int32")

        pred = model(
            [
                tf.convert_to_tensor(branch_input, dtype=tf.float32),
                trunk_tensor,
                tf.convert_to_tensor(bc_tiled, dtype=tf.int32),
            ],
            training=False,
        )

        w_pred = pred.numpy().reshape(w_true.shape)

        rel_l2 = np.linalg.norm(w_pred - w_true) / (np.linalg.norm(w_true) + 1e-12)
        rmse = np.sqrt(np.mean((w_pred - w_true) ** 2))

        true_norm = np.linalg.norm(w_true.ravel())
        pred_norm = np.linalg.norm(w_pred.ravel())
        corr = np.sum(w_pred.ravel() * w_true.ravel()) / (
            true_norm * pred_norm + 1e-12
        )

        true_peak = np.max(np.abs(w_true))
        pred_peak = np.max(np.abs(w_pred))
        true_rms = np.sqrt(np.mean(w_true ** 2))
        pred_rms = np.sqrt(np.mean(w_pred ** 2))

        if verbose:
            print(
                f"    [RefVal] i={i:03d} | "
                f"val_idx={val_idx:04d} | "
                f"bc={bc_name_all[i]} | "
                f"l={ell:.2f} | "
                f"rel={rel_l2:.6e} | "
                f"RMSE={rmse:.6e} | "
                f"corr={corr:.6e} | "
                f"true_peak={true_peak:.6e} | "
                f"pred_peak={pred_peak:.6e} | "
                f"true_rms={true_rms:.6e} | "
                f"pred_rms={pred_rms:.6e} | "
                f"true_min={np.min(w_true):.6e} | "
                f"true_max={np.max(w_true):.6e} | "
                f"pred_min={np.min(w_pred):.6e} | "
                f"pred_max={np.max(w_pred):.6e}"
            )
        
        rel_list.append(rel_l2)
        rmse_list.append(rmse)
        corr_list.append(corr)
        bc_name_list.append(bc_name_all[i])

        if verbose:
            ell = float(ls_all[i]) if ls_all is not None else np.nan
            print(
                f"    [RefVal] sample={i:03d} | "
                f"bc={bc_name_all[i]} | "
                f"l={ell:.2f} | "
                f"rel={rel_l2:.6e} | "
                f"RMSE={rmse:.6e} | "
                f"corr={corr:.6e}"
            )

    rel_arr = np.array(rel_list, dtype=np.float64)
    rmse_arr = np.array(rmse_list, dtype=np.float64)
    corr_arr = np.array(corr_list, dtype=np.float64)

    per_bc = {}
    per_bc_means = []

    for bc_name in sorted(set(bc_name_list)):
        idx = [j for j, name in enumerate(bc_name_list) if name == bc_name]
        vals = rel_arr[idx]

        mean_i = float(vals.mean())
        std_i = float(vals.std())

        per_bc[bc_name] = {
            "rel_l2_mean": mean_i,
            "rel_l2_std": std_i,
            "n": len(idx),
        }
        per_bc_means.append(mean_i)

    per_bc_means = np.array(per_bc_means, dtype=np.float64)

    macro_rel_mean = float(per_bc_means.mean())
    macro_rel_std = float(per_bc_means.std())

    # Balanced score: low average error and small difference among boundary types.
    ref_score = macro_rel_mean + macro_rel_std
    
    metrics = {
        "rel_l2_mean": float(rel_arr.mean()),
        "rel_l2_std": float(rel_arr.std()),
        "macro_rel_l2_mean": float(macro_rel_mean),
        "macro_rel_l2_std": float(macro_rel_std),
        "rmse_mean": float(rmse_arr.mean()),
        "rmse_std": float(rmse_arr.std()),
        "corr_mean": float(corr_arr.mean()),
        "corr_min": float(corr_arr.min()),
        "ref_score": float(ref_score),
        "per_bc": per_bc,
    }
    
    if verbose:
        print(
            f"[RefVal] relL2={metrics['rel_l2_mean']:.6e} | "
            f"std={metrics['rel_l2_std']:.6e} | "
            f"macro={metrics['macro_rel_l2_mean']:.6e} | "
            f"macro_std={metrics['macro_rel_l2_std']:.6e} | "
            f"RMSE={metrics['rmse_mean']:.6e} | "
            f"corr_mean={metrics['corr_mean']:.6e} | "
            f"corr_min={metrics['corr_min']:.6e} | "
            f"ref_score={metrics['ref_score']:.6e}"
        )

        print("  Per-boundary reference validation:")
        for bc_name, item in per_bc.items():
            print(
                f"    {bc_name}: "
                f"rel={item['rel_l2_mean']:.6e} ± {item['rel_l2_std']:.6e} | "
                f"n={item['n']}"
            )

    return metrics


def train_model_mixed_boundary(
    model,
    train_bundle,
    val_dataset,    
    ref_val_bundle,
    x_pde,
    x_bc,
    cfg,
):
    # --------------------------------------------------
    # 1) 读取 main.py 传入的分层训练数据
    # --------------------------------------------------
    required_keys = ["u_branch", "q_raw", "bc", "ls"]

    for key in required_keys:
        if key not in train_bundle:
            raise KeyError(
                f"train_bundle must contain key '{key}', "
                f"but got keys: {list(train_bundle.keys())}"
            )

    u_train = train_bundle["u_branch"]
    q_train = train_bundle["q_raw"]
    bc_train = train_bundle["bc"]
    ls_train = train_bundle["ls"]

    if not (
        len(u_train) == len(q_train) == len(bc_train) == len(ls_train)
    ):
        raise ValueError(
            "u_train, q_train, bc_train, and ls_train must have the same length. "
            f"Got len(u_train)={len(u_train)}, "
            f"len(q_train)={len(q_train)}, "
            f"len(bc_train)={len(bc_train)}, "
            f"len(ls_train)={len(ls_train)}."
        )

    num_train_samples = len(u_train)
    num_val_samples = getattr(cfg, "num_val_samples", None)

    num_train_steps = int(math.ceil(num_train_samples / cfg.batch_size))

    if num_val_samples is None:
        num_val_steps = int(math.ceil(cfg.num_val_samples / cfg.batch_size))
    else:
        num_val_steps = int(math.ceil(num_val_samples / cfg.batch_size))

    optimizer = build_optimizer(cfg, num_train_steps)

    train_step_fn = make_train_step(model, optimizer, cfg, x_pde,x_bc)
    val_step_fn = make_val_step(model, cfg, x_pde,x_bc)

    # --------------------------------------------------
    # 2) 训练记录
    # --------------------------------------------------
    history = {
        "train_total": [],
        "train_pde": [],
        "train_bc": [],        

        "val_total": [],
        "val_pde": [],
        "val_bc": [],         

        
    }

    history["ref_score"] = []
    history["ref_rel_l2"] = []
    history["ref_rel_l2_std"] = []
    
    best_val = np.inf
    
    best_val_ckpt_path = os.path.join(
        cfg.save_dir,
        "best_residual_weights"
    )

        
    ref_best = np.inf
    
    # --------------------------------------------------
    # 3) 分层相关长度与采样比例
    # --------------------------------------------------
    l_values = cfg.l_values

    stratified_ratios =cfg.stratified_ratios

    if len(l_values) != len(stratified_ratios):
        raise ValueError(
            "cfg.stratified_l_values and cfg.stratified_ratios must have "
            f"the same length, but got {len(l_values)} and {len(stratified_ratios)}."
        )

    # --------------------------------------------------
    # 4) 训练循环
    # --------------------------------------------------
    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_one_epoch_same_load_multibc(
        u_train=u_train,
        q_train=q_train,
        bc_train=bc_train,
        ls_train=ls_train,
        load_id_train=train_bundle["load_id"],
        num_steps=num_train_steps,
        batch_size=cfg.batch_size,
        step_fn=train_step_fn,
        seed=getattr(cfg, "train_seed", 2024) + epoch,
)

        history["train_total"].append(train_metrics["total"])
        history["train_pde"].append(train_metrics["pde"])
        history["train_bc"].append(train_metrics["bc"])
        
        
        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:05d} | "
                f"Train Total: {train_metrics['total']:.6e} | "
                f"Train PDE: {train_metrics['pde']:.6e} | "
                f"Train BC: {train_metrics['bc']:.6e} | "                
            )

        # --------------------------------------------------
        # 5) 残差验证
        # --------------------------------------------------
        if epoch % cfg.val_every == 0:
            val_metrics = run_one_epoch(
                dataset=val_dataset,
                num_steps=num_val_steps,
                step_fn=val_step_fn,
            )

            history["val_total"].append(val_metrics["total"])
            history["val_pde"].append(val_metrics["pde"])
            history["val_bc"].append(val_metrics["bc"])

            print(
                f"[Val {epoch:05d}] "
                f"Total: {val_metrics['total']:.6e} | "
                f"PDE: {val_metrics['pde']:.6e} | "
                f"BC: {val_metrics['bc']:.6e} |"                
            )

            if cfg.save_best_by_val and val_metrics["total"] < best_val:
                best_val = val_metrics["total"]
                model.save_weights(best_val_ckpt_path)
                print(f"Saved best residual checkpoint: {best_val_ckpt_path}")

        # --------------------------------------------------
        # 6 参考解最优验证
        # --------------------------------------------------
        if epoch % cfg.ref_val_every == 0:
            ref_metrics = evaluate_reference_validation(
                model=model,
                ref_val_bundle=ref_val_bundle,
                verbose=True,
            )
            ref_rel_l2 = ref_metrics["rel_l2_mean"]
            ref_rel_l2_std = ref_metrics["rel_l2_std"]
            ref_score = ref_metrics["ref_score"]

            history["ref_score"].append(ref_score)
            history["ref_rel_l2"].append(ref_rel_l2)
            history["ref_rel_l2_std"].append(ref_rel_l2_std)

            if ref_score < ref_best:
                ref_best = ref_score

                best_ref_path = os.path.join(cfg.save_dir, "best_ref_weights")
                model.save_weights(best_ref_path)
                
                save_loss_history(
                    history,
                    cfg.save_dir,
                    epoch,
                )
                
                print(
                    f"Saved best reference checkpoint: {best_ref_path} | "
                    f"ref_score={ref_score:.6e} | "
                    f"relL2={ref_rel_l2:.6e} | "
                    f"std={ref_rel_l2_std:.6e}"
                )
            else:
                print(
                    f"Skip saving best_ref_weights: "
                    f"ref_score={ref_score:.6e} | ref_best={ref_best:.6e}"
                )
        
        # --------------------------------------------------
        # 7) 周期性保存 checkpoint
        # --------------------------------------------------
        if epoch % cfg.save_every == 0:
            save_loss_history(
                history,
                cfg.save_dir,
                epoch,
            )

            save_model_weights(
                model,
                cfg.save_dir,
                epoch,
            )

    save_loss_history(
        history,
        cfg.save_dir,
        cfg.epochs,
    )

    save_model_weights(
        model,
        cfg.save_dir,
        cfg.epochs,
    )

    return history
