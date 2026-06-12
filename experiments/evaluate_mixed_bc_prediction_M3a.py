import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config.default_config import Config
from data.dataset import set_seed
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform
from validation.truth_series import solve_opposite_ss_plate_by_levy_fd



# --------------------------------------------------
# Branch input mode
# --------------------------------------------------
# Options:
#   "saved"       : use u_val_branch.npy directly
#   "load_only"   : u_branch = q_raw / q0
#   "direct_code" : u_branch = concat(q_raw / q0, bc_code)
branch_input_mode = "direct_code"


# Example:
# D:/Program/Anaconda/envs/TF2.x/python.exe -m experiments.evaluate_mixed_bc_prediction_M3a

def solve_ssss_plate_by_sine_lstsq(
    sensor_points,
    q_sensor,
    X_eval,
    Y_eval,
    a,
    b,
    D,
    num_terms=50,
):
    """
    Four-edge simply supported plate reference solution for a general load.

    q(x,y) is first approximated by a sine-series expansion:
        q(x,y) ≈ sum Q_mn sin(m*pi*x/a) sin(n*pi*y/b)

    For SSSS Kirchhoff plate:
        w_mn = Q_mn / [D*pi^4*((m/a)^2 + (n/b)^2)^2]

    For GRF-based loads, this is a sine-series reference solution rather than
    a closed-form analytical solution.
    """
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    x = sensor_points[:, 0]
    y = sensor_points[:, 1]

    basis_cols = []
    modes = []

    for m_ in range(1, num_terms + 1):
        for n_ in range(1, num_terms + 1):
            phi = (
                np.sin(m_ * np.pi * x / a)
                * np.sin(n_ * np.pi * y / b)
            )
            basis_cols.append(phi)
            modes.append((m_, n_))

    A = np.stack(basis_cols, axis=1)
    coeffs, *_ = np.linalg.lstsq(A, q_sensor, rcond=None)

    w_ref = np.zeros_like(X_eval, dtype=np.float64)

    for coef, (m_, n_) in zip(coeffs, modes):
        denom = D * np.pi ** 4 * ((m_ / a) ** 2 + (n_ / b) ** 2) ** 2
        w_coef = coef / denom

        w_ref += (
            w_coef
            * np.sin(m_ * np.pi * X_eval / a)
            * np.sin(n_ * np.pi * Y_eval / b)
        )

    return w_ref.astype(np.float32)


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
    """
    Stable SSSS Kirchhoff plate reference solution for regular-grid load samples.

    q(x,y) is projected onto sine basis by numerical integration:
        Q_mn = 4/(ab) ∫∫ q(x,y) sin(mπx/a) sin(nπy/b) dxdy

    For SSSS plate:
        w_mn = Q_mn / [Dπ^4((m/a)^2 + (n/b)^2)^2]
    """
    sensor_points = np.asarray(sensor_points, dtype=np.float64)
    q_sensor = np.asarray(q_sensor, dtype=np.float64).reshape(-1)

    x_unique = np.unique(np.round(sensor_points[:, 0], 12))
    y_unique = np.unique(np.round(sensor_points[:, 1], 12))

    nx = len(x_unique)
    ny = len(y_unique)

    if nx * ny != q_sensor.size:
        raise ValueError(
            "sensor_points do not form a regular tensor grid, "
            f"nx*ny={nx*ny}, q_size={q_sensor.size}"
        )

    # 按 y 再按 x 排序，保证 q_grid 与 meshgrid(x_unique, y_unique) 对应
    order = np.lexsort((sensor_points[:, 0], sensor_points[:, 1]))
    q_sorted = q_sensor[order]
    q_grid = q_sorted.reshape(ny, nx)

    # 模态数不能远大于网格分辨率，否则会产生混叠和不稳定
    max_terms = min(nx - 1, ny - 1)
    num_terms = min(num_terms, max_terms)

    # 如果传感点不含边界，积分时补上边界。由于 sin 在边界为 0，边界 integrand 为 0。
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

    for m_ in range(1, num_terms + 1):
        for n_ in range(1, num_terms + 1):
            basis_sensor = (
                np.sin(m_ * np.pi * Xs / a)
                * np.sin(n_ * np.pi * Ys / b)
            )

            integrand = q_full * basis_sensor

            # 先对 x 积分，再对 y 积分
            integral_x = np.trapz(integrand, x_full, axis=1)
            integral_xy = np.trapz(integral_x, y_full)

            Q_mn = 4.0 / (a * b) * integral_xy

            denom = D * np.pi ** 4 * ((m_ / a) ** 2 + (n_ / b) ** 2) ** 2
            w_mn = Q_mn / denom

            w_ref += (
                w_mn
                * np.sin(m_ * np.pi * X_eval / a)
                * np.sin(n_ * np.pi * Y_eval / b)
            )

    print(f"Use sine projection reference solution with num_terms={num_terms}")

    return w_ref.astype(np.float32)


def bc_to_name(bc):
    """
    bc order: [bottom, top, left, right]
    0 = simply supported, 1 = clamped, 2 = free
    """
    mapping = {0: "S", 1: "C", 2: "F"}
    return "".join(mapping[int(v)] for v in bc)


def make_branch_input(u_sensor, num_query_points):
    """
    u_sensor: shape (num_branch_input_dim,)
    return: shape (num_query_points, num_branch_input_dim)
    """
    return np.repeat(u_sensor[None, :], num_query_points, axis=0).astype(np.float32)


def build_model(cfg, branch_input_dim):
    """
    Rebuild the same model structure as used in mixed-boundary training.
    """
    output_transform = apply_boundary_output_transform if cfg.use_output_transform else None

    model = DeepONetBoundary(
        branch_input_dim=branch_input_dim,
        trunk_input_dim=cfg.trunk_input_dim,
        branch_hidden=cfg.branch_hidden,
        trunk_hidden=cfg.trunk_hidden,
        emb_dim=cfg.emb_dim,
        bc_layers=cfg.bc_layers,
        mix_layers=cfg.mix_layers,
        use_bem=getattr(cfg, "use_bem", True),
        use_mixing=cfg.use_mixing,
        output_transform=output_transform,
    )

    dummy_u = tf.zeros((1, branch_input_dim), dtype=tf.float32)
    dummy_x = tf.zeros((1, cfg.trunk_input_dim), dtype=tf.float32)
    dummy_bc = tf.zeros((1, 4), dtype=tf.int32)

    _ = model([dummy_u, dummy_x, dummy_bc], training=False)

    return model


def plot_mixed_bc_prediction(
    sensor_points,
    q_sensor,
    X_grid,
    Y_grid,
    w_pred,
    bc_sample,
    sample_index,
    ell,
    save_path,
):
    """
    Plot physical load and predicted deflection for one mixed-boundary sample.
    No reference solution is used here.
    """
    bc_name = bc_to_name(bc_sample)

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5))

    c0 = axs[0].tricontourf(
        sensor_points[:, 0],
        sensor_points[:, 1],
        q_sensor,
        levels=50,
        cmap="jet",
    )
    axs[0].set_title("Load field")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("y")
    axs[0].set_aspect("equal")
    plt.colorbar(c0, ax=axs[0])

    c1 = axs[1].contourf(
        X_grid,
        Y_grid,
        w_pred,
        levels=50,
        cmap="jet",
    )
    axs[1].set_title("BPI-DeepONet prediction")
    axs[1].set_xlabel("x")
    axs[1].set_ylabel("y")
    axs[1].set_aspect("equal")
    plt.colorbar(c1, ax=axs[1])

    fig.suptitle(
        f"sample={sample_index}, bc={bc_name} {tuple(bc_sample.tolist())}, "
        f"l={ell:.2f}"
    )

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=600)

    plt.close(fig)


def evaluate_one_sample(
    model,
    cfg,
    sensor_points,
    X_grid,
    Y_grid,
    trunk_input,
    trunk_tensor,
    q_raw,
    u_all,
    bc_all,
    ls,
    split,
    sample_index,
    out_dir,
    plot=True,
):
    q_sensor = q_raw[sample_index].astype(np.float32)
    bc_sample = bc_all[sample_index].astype(np.int32)

    if u_all is not None:
        u_sensor = u_all[sample_index].astype(np.float32)
    else:
        # Fallback for the new successful input form:
        # u_branch = q_raw / q0
        q0_bg = getattr(cfg, "background_q0", 1.0)
        u_sensor = (q_sensor / q0_bg).astype(np.float32)

    ell = float(ls[sample_index]) if ls is not None else np.nan

    branch_input = make_branch_input(
        u_sensor=u_sensor,
        num_query_points=trunk_input.shape[0],
    )

    bc_query = np.repeat(
        bc_sample[None, :],
        trunk_input.shape[0],
        axis=0,
    ).astype(np.int32)

    pred = model(
        [
            tf.convert_to_tensor(branch_input, dtype=tf.float32),
            trunk_tensor,
            tf.convert_to_tensor(bc_query, dtype=tf.int32),
        ],
        training=False,
    )

    m = X_grid.shape[0]
    w_pred = pred.numpy().reshape(m, m)

    pred_peak = float(np.max(np.abs(w_pred)))
    pred_norm = float(np.linalg.norm(w_pred.ravel()))
    pred_rms = float(np.sqrt(np.mean(w_pred ** 2)))
    pred_min = float(np.min(w_pred))
    pred_max = float(np.max(w_pred))

    result = {
        "split": split,
        "sample_index": int(sample_index),
        "ell": ell,
        "bc_tuple": tuple(bc_sample.tolist()),
        "bc_name": bc_to_name(bc_sample),
        "pred_peak": pred_peak,
        "pred_norm": pred_norm,
        "pred_rms": pred_rms,
        "pred_min": pred_min,
        "pred_max": pred_max,
    }

    print(
        f"[{split} sample {sample_index:04d}] "
        f"bc={result['bc_name']} {result['bc_tuple']} | "
        f"l={ell:.2f} | "
        f"pred_peak={pred_peak:.6e} | "
        f"pred_norm={pred_norm:.6e} | "
        f"pred_min={pred_min:.6e} | "
        f"pred_max={pred_max:.6e}"
    )

    sample_dir = os.path.join(out_dir, f"sample_{sample_index:04d}_{result['bc_name']}")
    os.makedirs(sample_dir, exist_ok=True)

    np.save(os.path.join(sample_dir, "w_pred.npy"), w_pred)
    np.save(os.path.join(sample_dir, "q_sensor.npy"), q_sensor)
    np.save(os.path.join(sample_dir, "u_sensor.npy"), u_sensor)
    np.save(os.path.join(sample_dir, "bc.npy"), bc_sample)

    if plot:
        plot_mixed_bc_prediction(
            sensor_points=sensor_points,
            q_sensor=q_sensor,
            X_grid=X_grid,
            Y_grid=Y_grid,
            w_pred=w_pred,
            bc_sample=bc_sample,
            sample_index=sample_index,
            ell=ell,
            save_path=os.path.join(sample_dir, "mixed_bc_prediction.pdf"),
        )

    return result


def select_samples_one_per_bc(bc_all, max_samples=None):
    """
    Select one representative sample for each boundary-condition type.
    """
    selected = []
    seen = set()

    for i, bc in enumerate(bc_all):
        key = tuple(bc.tolist())
        if key not in seen:
            selected.append(i)
            seen.add(key)

        if max_samples is not None and len(selected) >= max_samples:
            break

    return selected


def bc_tuple_to_name(bc):
    bc = tuple(int(x) for x in bc)

    mapping = {
        (0, 0, 0, 0): "SSSS",
        (1, 1, 1, 1): "CCCC",
        (0, 1, 0, 1): "SCSC",
        (1, 0, 1, 0): "CSCS",
        (0, 0, 1, 1): "SSCC",
        (1, 1, 0, 0): "CCSS",
    }
    return mapping.get(bc, str(bc))

def plot_prediction_only(X_grid, Y_grid, w_pred, title, save_path=None):
    fig, ax = plt.subplots(1, 1, figsize=(5.5, 4.5))

    c = ax.contourf(
        X_grid,
        Y_grid,
        w_pred,
        levels=50,
        cmap="jet",
    )
    plt.colorbar(c, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)
    
    
def plot_ssss_reference_prediction_error(
    X_grid,
    Y_grid,
    w_true,
    w_pred,
    title_prefix,
    save_path=None,
):
    abs_err = np.abs(w_true - w_pred)

    vmin = min(np.min(w_true), np.min(w_pred))
    vmax = max(np.max(w_true), np.max(w_pred))

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))

    c0 = axs[0].contourf(
        X_grid, Y_grid, w_true,
        levels=50, cmap="jet", vmin=vmin, vmax=vmax
    )
    axs[0].set_title("Reference solution")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("y")
    axs[0].set_aspect("equal")
    plt.colorbar(c0, ax=axs[0])

    c1 = axs[1].contourf(
        X_grid, Y_grid, w_pred,
        levels=50, cmap="jet", vmin=vmin, vmax=vmax
    )
    axs[1].set_title("BPI-DeepONet prediction")
    axs[1].set_xlabel("x")
    axs[1].set_ylabel("y")
    axs[1].set_aspect("equal")
    plt.colorbar(c1, ax=axs[1])

    c2 = axs[2].contourf(
        X_grid, Y_grid, abs_err,
        levels=50, cmap="hot"
    )
    axs[2].set_title("Absolute error")
    axs[2].set_xlabel("x")
    axs[2].set_ylabel("y")
    axs[2].set_aspect("equal")
    plt.colorbar(c2, ax=axs[2])

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)    


def predict_one_sample_field(
    model,
    trunk_tensor,
    trunk_input,
    u_sensor,
    bc_sample,
    grid_size,
):
    branch_input = np.repeat(
        u_sensor[None, :],
        trunk_input.shape[0],
        axis=0
    ).astype(np.float32)

    bc_tiled = np.repeat(
        bc_sample[None, :],
        trunk_input.shape[0],
        axis=0
    ).astype(np.int32)

    pred = model(
        [
            tf.convert_to_tensor(branch_input, dtype=tf.float32),
            trunk_tensor,
            tf.convert_to_tensor(bc_tiled, dtype=tf.int32),
        ],
        training=False,
    )

    w_pred = pred.numpy().reshape(grid_size, grid_size)
    return w_pred

import numpy as np



def select_samples_same_load_all_bc(
    bc_all,
    load_id_all,
    target_load_id=None,
    bc_pool=None,
):
    """
    Select one group of samples with the same load_id and all boundary types.

    bc_all:      (num_samples, 4)
    load_id_all: (num_samples,)
    target_load_id:
        None -> automatically find the first load_id that has all bc types.
        int  -> use this load_id if it contains all bc types.

    Returns:
        sample_indices: list[int]
        selected_load_id: int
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

    bc_pool = [tuple(int(v) for v in bc) for bc in bc_pool]

    if target_load_id is None:
        candidate_load_ids = [int(v) for v in np.unique(load_id_all)]
    else:
        candidate_load_ids = [int(target_load_id)]

    for load_id in candidate_load_ids:
        indices = []

        for bc_tuple in bc_pool:
            bc_arr = np.array(bc_tuple, dtype=np.int32)

            idx = np.where(
                (load_id_all == load_id)
                & np.all(bc_all == bc_arr, axis=1)
            )[0]

            if len(idx) == 0:
                indices = []
                break

            indices.append(int(idx[0]))

        if len(indices) == len(bc_pool):
            return indices, load_id

    raise ValueError(
        "No load_id contains all requested boundary conditions. "
        "Please check val_load_id.npy and bc_val.npy."
    )


def plot_six_bc_prediction_panel_normalized(
    X_grid,
    Y_grid,
    pred_fields,
    save_path,
    load_id=None,
    ell=None,
    title=None,
    dpi=300,
):
    """
    Plot normalized predicted deflection fields under six boundary configurations.

    Each subplot is normalized by its own peak value:
        w_plot = w / max(|w|)

    The physical peak value is still shown in each subplot title.
    This is more suitable for showing spatial patterns under different BCs.
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    bc_order = ["SSSS", "CCCC", "SCSC", "CSCS", "SSCC", "CCSS"]

    missing = [name for name in bc_order if name not in pred_fields]
    if missing:
        raise ValueError(f"Missing prediction fields for: {missing}")

    cmap = "jet"
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(10.5, 6.2),
        constrained_layout=True,
    )

    axes = axes.ravel()

    for ax, bc_name in zip(axes, bc_order):
        w = np.asarray(pred_fields[bc_name])

        # Remove tiny negative artifacts for visualization
        w_nonneg = np.maximum(w, 0.0)

        peak = float(np.max(np.abs(w_nonneg)))
        if peak > 0.0:
            w_plot = w_nonneg / peak
        else:
            w_plot = w_nonneg

        im = ax.imshow(
            w_plot,
            origin="lower",
            extent=[
                float(np.min(X_grid)),
                float(np.max(X_grid)),
                float(np.min(Y_grid)),
                float(np.max(Y_grid)),
            ],
            cmap=cmap,
            norm=norm,
            interpolation="bicubic",
            aspect="equal",
        )

        ax.set_aspect("equal")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")

        ax.set_title(
            f"{bc_name}\npeak={peak:.3e}",
            fontsize=10,
        )

    # Shared colorbar for normalized fields
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        ax=axes.tolist(),
        shrink=0.92,
        pad=0.02,
    )
    cbar.set_label("Normalized predicted deflection")

    if title is None:
        if load_id is not None and ell is not None:
            title = (
                f"Normalized predicted deflection fields under six boundary configurations "
                f"(load_id={load_id}, $\\ell$={ell:.2f})"
            )
        elif load_id is not None:
            title = (
                f"Normalized predicted deflection fields under six boundary configurations "
                f"(load_id={load_id})"
            )
        else:
            title = "Normalized predicted deflection fields under six boundary configurations"

    fig.suptitle(title, fontsize=12)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(save_path.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)



def make_bc_onehot(bc_all, num_classes=2):
    """
    bc_all: (N, 4), values are 0 or 1 for S/C.
    return: (N, 8), one-hot boundary code.
    """
    bc_all = np.asarray(bc_all, dtype=np.int32)

    if np.any(bc_all < 0) or np.any(bc_all >= num_classes):
        raise ValueError(
            f"bc_all contains invalid values for num_classes={num_classes}. "
            f"Unique values: {np.unique(bc_all)}"
        )

    bc_onehot = np.eye(num_classes, dtype=np.float32)[bc_all]  # (N, 4, 2)
    bc_onehot = bc_onehot.reshape(bc_all.shape[0], -1)         # (N, 8)

    return bc_onehot


def main():
    cfg = Config()
    set_seed(cfg.seed)

    # --------------------------------------------------
    # 0) Settings
    # --------------------------------------------------
    save_dir = cfg.save_dir
    split = "val"

    # New same-load multi-BC evaluation.
    # If val_load_id.npy exists, this selects the same load under all BCs.
    same_load_all_bc = True
    target_load_id = 4  # e.g. set to 0 if you want a specific load_id

    # Fallback: if load_id does not exist, select one sample for each BC type.
    one_per_bc = True
    num_eval_samples = 12

    # Recommended for current mixed-BC experiments.
    # If you saved epoch weights, you can set e.g. "weights_epoch_0700".
    weight_name = "best_residual_weights"


    out_dir = os.path.join(save_dir, f"mixed_bc_prediction_{split}")
    os.makedirs(out_dir, exist_ok=True)

    # --------------------------------------------------
    # 1) Load saved data
    # --------------------------------------------------
    q_path = os.path.join(save_dir, f"q_{split}_raw.npy")
    u_path = os.path.join(save_dir, f"u_{split}_branch.npy")
    bc_path = os.path.join(save_dir, f"bc_{split}.npy")
    ls_path = os.path.join(save_dir, f"ls_{split}.npy")
    load_id_path = os.path.join(save_dir, f"{split}_load_id.npy")
    sensor_path = os.path.join(save_dir, "branch_sensor_points.npy")
    weight_path = os.path.join(save_dir, weight_name)

    if not os.path.exists(q_path):
        raise FileNotFoundError(q_path)

    if not os.path.exists(bc_path):
        raise FileNotFoundError(
            f"{bc_path} not found. Please save bc_{split}.npy during mixed-boundary training."
        )

    if not os.path.exists(sensor_path):
        raise FileNotFoundError(sensor_path)

    # if not os.path.exists(weight_path):
    #     raise FileNotFoundError(weight_path)

    q_raw = np.load(q_path).astype(np.float32)
    bc_all = np.load(bc_path).astype(np.int32)
    sensor_points = np.load(sensor_path).astype(np.float32)

    # --------------------------------------------------
    # Construct Branch input consistently with the trained model
    # --------------------------------------------------
    if os.path.exists(u_path):
        u_all = np.load(u_path).astype(np.float32)
        print("Loaded saved branch input:", u_path)
    else:
        raise FileNotFoundError(
            f"{u_path} not found. Please evaluate with the saved Branch input "
            "used during training to ensure consistency."
        )

    branch_input_dim = int(u_all.shape[1])

    print("Evaluation branch input:")
    print("  u_all shape =", u_all.shape)
    print("  branch_input_dim =", branch_input_dim)

    if os.path.exists(ls_path):
        ls = np.load(ls_path).astype(np.float32)
    else:
        ls = None

    if os.path.exists(load_id_path):
        load_id_all = np.load(load_id_path).astype(np.int32)
        print("Loaded load_id:", load_id_path)
    else:
        load_id_all = None
        print("WARNING: load_id file not found. Fallback to one sample per BC.")

    if q_raw.shape[0] != bc_all.shape[0]:
        raise ValueError(
            f"q_raw and bc_all sample count mismatch: "
            f"q_raw={q_raw.shape}, bc_all={bc_all.shape}"
        )

    if q_raw.shape[1] != sensor_points.shape[0]:
        raise ValueError(
            f"q_raw sensor dim and sensor_points mismatch: "
            f"q_raw.shape={q_raw.shape}, sensor_points.shape={sensor_points.shape}"
        )

    if u_all is not None and u_all.shape[0] != q_raw.shape[0]:
        raise ValueError(
            f"u_all and q_raw sample count mismatch: "
            f"u_all={u_all.shape}, q_raw={q_raw.shape}"
        )

    if load_id_all is not None and load_id_all.shape[0] != q_raw.shape[0]:
        raise ValueError(
            f"load_id_all and q_raw sample count mismatch: "
            f"load_id_all={load_id_all.shape}, q_raw={q_raw.shape}"
        )

    branch_input_dim = int(u_all.shape[1])
    
    print("\nLoaded mixed-boundary dataset:")
    print("  save_dir =", os.path.abspath(save_dir))
    print("  split =", split)
    print("  q_raw shape =", q_raw.shape)
    print("  u_branch shape =", None if u_all is None else u_all.shape)
    print("  bc_all shape =", bc_all.shape)
    print("  load_id shape =", None if load_id_all is None else load_id_all.shape)
    print("  sensor_points shape =", sensor_points.shape)
    print("  branch_input_dim =", branch_input_dim)

    # --------------------------------------------------
    # 2) Query grid
    # --------------------------------------------------
    a, b = cfg.a, cfg.b

    m = 81
    x = np.linspace(0, a, m)
    y = np.linspace(0, b, m)
    X_grid, Y_grid = np.meshgrid(x, y)

    trunk_input = np.vstack([X_grid.ravel(), Y_grid.ravel()]).T.astype(np.float32)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    np.save(os.path.join(out_dir, "X_grid.npy"), X_grid)
    np.save(os.path.join(out_dir, "Y_grid.npy"), Y_grid)

    
    # --------------------------------------------------
    # 3) Build M1 model and load weights
    #    M1: direct boundary code baseline
    #    saved u_branch = q_raw / q0
    #    DeepONetBoundary internally concatenates bc when use_bem=False
    # --------------------------------------------------
    
    output_transform = apply_boundary_output_transform if cfg.use_output_transform else None
    
    model = DeepONetBoundary(
        branch_input_dim=branch_input_dim,
        trunk_input_dim=cfg.trunk_input_dim,
        branch_hidden=cfg.branch_hidden,
        trunk_hidden=cfg.trunk_hidden,
        emb_dim=cfg.emb_dim,
        bc_layers=cfg.bc_layers,
        mix_layers=cfg.mix_layers,
        use_bem=False,          # important for M1
        use_mixing=False,       # dot-product fusion
        output_transform=output_transform,  # M1 has no output transformation
    )

    dummy_u = tf.zeros((1, branch_input_dim), dtype=tf.float32)
    dummy_x = tf.zeros((1, cfg.trunk_input_dim), dtype=tf.float32)
    dummy_bc = tf.zeros((1, 4), dtype=tf.int32)
    _ = model([dummy_u, dummy_x, dummy_bc], training=False)

    print("\n[EVAL MODEL CHECK]")
    print("  saved u_branch dim =", branch_input_dim)
    for v in model.trainable_variables:
        if "kernel" in v.name and len(v.shape) == 2:
            print("  first dense kernel:", v.name, v.shape)
            break

    print("\nLoading checkpoint:", weight_path)
    model.load_weights(weight_path)

    # --------------------------------------------------
    # 4) Select samples
    # --------------------------------------------------
    bc_pool = [
        (0, 0, 0, 0),  # SSSS
        (1, 1, 1, 1),  # CCCC
        (0, 1, 0, 1),  # SCSC
        (1, 0, 1, 0),  # CSCS
        (0, 0, 1, 1),  # SSCC
        (1, 1, 0, 0),  # CCSS
    ]

    selected_load_id = None

    if same_load_all_bc and load_id_all is not None:
        sample_indices, selected_load_id = select_samples_same_load_all_bc(
            bc_all=bc_all,
            load_id_all=load_id_all,
            target_load_id=target_load_id,
            bc_pool=bc_pool,
        )

        print("\nEvaluate same-load multi-BC samples:")
        print("  selected_load_id =", selected_load_id)
        print("  sample_indices =", sample_indices)

    elif one_per_bc:
        sample_indices = select_samples_one_per_bc(
            bc_all,
            max_samples=num_eval_samples,
        )

        print("\nEvaluate one sample per BC:")
        print("  sample_indices =", sample_indices)

    else:
        num_eval = min(num_eval_samples, q_raw.shape[0])
        sample_indices = list(range(num_eval))

        print("\nEvaluate first samples:")
        print("  sample_indices =", sample_indices)

    # --------------------------------------------------
    # 5) Predict and plot
    # --------------------------------------------------
    six_bc_pred_fields = {}
    six_bc_ell = None
    six_bc_load_id = None
    results = []

    for sample_index in sample_indices:
        q_sensor = q_raw[sample_index].astype(np.float32)

        u_sensor = u_all[sample_index].astype(np.float32)

        bc_sample = bc_all[sample_index].astype(np.int32)
        bc_tuple = tuple(int(x) for x in bc_sample)
        bc_name = bc_tuple_to_name(bc_sample)

        ell = float(ls[sample_index]) if ls is not None else np.nan
        load_id = int(load_id_all[sample_index]) if load_id_all is not None else -1

        w_pred = predict_one_sample_field(
            model=model,
            trunk_tensor=trunk_tensor,
            trunk_input=trunk_input,
            u_sensor=u_sensor,
            bc_sample=bc_sample,
            grid_size=m,
        )

        
        
        pred_peak = np.max(np.abs(w_pred))
        pred_norm = np.linalg.norm(w_pred.ravel())
        pred_min = np.min(w_pred)
        pred_max = np.max(w_pred)

        six_bc_pred_fields[bc_name] = w_pred.copy()
        six_bc_ell = ell
        six_bc_load_id = load_id
        

        print(
            f"[{split} sample {sample_index:04d}] "
            f"load_id={load_id} | "
            f"bc={bc_name} {bc_tuple} | "
            f"l={ell:.2f} | "
            f"pred_peak={pred_peak:.6e} | "
            f"pred_norm={pred_norm:.6e} | "
            f"pred_min={pred_min:.6e} | "
            f"pred_max={pred_max:.6e}"
        )

        sample_dir = os.path.join(out_dir, f"sample_{sample_index:04d}_{bc_name}")
        os.makedirs(sample_dir, exist_ok=True)

        np.save(os.path.join(sample_dir, "w_pred.npy"), w_pred)
        np.save(os.path.join(sample_dir, "q_sensor.npy"), q_sensor)
        np.save(os.path.join(sample_dir, "u_sensor.npy"), u_sensor)
        np.save(os.path.join(sample_dir, "bc_sample.npy"), bc_sample)

        if load_id_all is not None:
            np.save(os.path.join(sample_dir, "load_id.npy"), np.array(load_id, dtype=np.int32))

        # 1) Plot prediction field for every BC.
        plot_prediction_only(
            X_grid=X_grid,
            Y_grid=Y_grid,
            w_pred=w_pred,
            title=f"{bc_name}, sample={sample_index}, load_id={load_id}, l={ell:.2f}",
            save_path=os.path.join(sample_dir, "prediction_only.png"),
        )

        # 2) Reference solution for SSSS / SSCC / CCSS.
        if bc_tuple == (0, 0, 0, 0):
            w_true = solve_ssss_plate_by_sine_projection_regular(
                sensor_points=sensor_points,
                q_sensor=q_sensor,
                X_eval=X_grid,
                Y_eval=Y_grid,
                a=cfg.a,
                b=cfg.b,
                D=cfg.D,
                num_terms=getattr(cfg, "truth_val_num_terms", 31),
            )

        elif bc_tuple in [(0, 0, 1, 1), (1, 1, 0, 0)]:
            # Your independent evaluation for SSCC / CCSS is normal,
            # so keep validating them here.
            w_true = solve_opposite_ss_plate_by_levy_fd(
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
            )

        else:
            w_true = None

        if w_true is not None:
            abs_err = np.abs(w_true - w_pred)

            rel_l2 = np.linalg.norm(w_pred - w_true) / (np.linalg.norm(w_true) + 1e-12)
            rmse = np.sqrt(np.mean((w_pred - w_true) ** 2))
            abs_err_max = np.max(abs_err)

            true_peak = np.max(np.abs(w_true))
            true_norm = np.linalg.norm(w_true.ravel())
            true_rms = np.sqrt(np.mean(w_true ** 2))

            np.save(os.path.join(sample_dir, "w_true.npy"), w_true)
            np.save(os.path.join(sample_dir, "abs_error.npy"), abs_err)

            plot_ssss_reference_prediction_error(
                X_grid=X_grid,
                Y_grid=Y_grid,
                w_true=w_true,
                w_pred=w_pred,
                title_prefix=f"{bc_name} boundary condition, load_id={load_id}, l={ell:.2f}",
                save_path=os.path.join(sample_dir, "reference_prediction_error.png"),
            )

            print(
                f"    Reference metrics | "
                f"true_peak={true_peak:.6e} | true_norm={true_norm:.6e} | true_rms={true_rms:.6e} | "
                f"relL2={rel_l2:.6e} | RMSE={rmse:.6e} | abs_err_max={abs_err_max:.6e}"
            )

        else:
            rel_l2 = np.nan
            rmse = np.nan
            abs_err_max = np.nan
            true_peak = np.nan
            true_norm = np.nan
            true_rms = np.nan

        results.append({
            "sample_index": int(sample_index),
            "load_id": int(load_id),
            "bc_name": bc_name,
            "bc_tuple": bc_tuple,
            "ell": float(ell),
            "pred_peak": float(pred_peak),
            "pred_norm": float(pred_norm),
            "pred_min": float(pred_min),
            "pred_max": float(pred_max),
            "true_peak": float(true_peak) if not np.isnan(true_peak) else np.nan,
            "true_norm": float(true_norm) if not np.isnan(true_norm) else np.nan,
            "true_rms": float(true_rms) if not np.isnan(true_rms) else np.nan,
            "rel_l2": float(rel_l2) if not np.isnan(rel_l2) else np.nan,
            "rmse": float(rmse) if not np.isnan(rmse) else np.nan,
            "abs_err_max": float(abs_err_max) if not np.isnan(abs_err_max) else np.nan,
        })



    # --------------------------------------------------
    # Save six-BC prediction panel for the same load
    # --------------------------------------------------
    required_bc_names = ["SSSS", "CCCC", "SCSC", "CSCS", "SSCC", "CCSS"]

    if all(name in six_bc_pred_fields for name in required_bc_names):
        panel_dir = os.path.join(
            out_dir,
            f"load_{six_bc_load_id:03d}"
            if six_bc_load_id is not None and six_bc_load_id >= 0
            else "load_unknown",
        )
        os.makedirs(panel_dir, exist_ok=True)

        panel_path = os.path.join(
            panel_dir,
            "six_bc_prediction_panel.png",
        )

        plot_six_bc_prediction_panel_normalized(
            X_grid=X_grid,
            Y_grid=Y_grid,
            pred_fields=six_bc_pred_fields,
            save_path=panel_path.replace(".png", "_normalized.png"),
            load_id=six_bc_load_id,
            ell=six_bc_ell,
        )

        print("Saved six-BC prediction panel to:", panel_path)
    else:
        print(
            "Skip six-BC panel because not all boundary prediction fields are available:",
            six_bc_pred_fields.keys(),
        )
    
    # --------------------------------------------------
    # 6) Save prediction summary
    # --------------------------------------------------
    if len(results) == 0:
        raise RuntimeError("No evaluation results were collected.")

    csv_path = os.path.join(out_dir, f"mixed_bc_prediction_{split}.csv")

    fieldnames = [
        "sample_index",
        "load_id",
        "bc_name",
        "bc_tuple",
        "ell",
        "pred_peak",
        "pred_norm",
        "pred_min",
        "pred_max",
        "true_peak",
        "true_norm",
        "true_rms",
        "rel_l2",
        "rmse",
        "abs_err_max",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    print("\nSaved mixed-boundary prediction summary to:", csv_path)
    print("Saved figures to:", os.path.abspath(out_dir))

if __name__ == "__main__":
    main()