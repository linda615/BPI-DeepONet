import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config.default_config import Config
from data.dataset import generate_interior_points, set_seed
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform


# D:/Program/Anaconda/envs/TF2.x/python.exe -m experiments.evaluate_saved_grf


def relative_l2_error(y_pred, y_true):
    return np.linalg.norm(y_pred - y_true) / (np.linalg.norm(y_true) + 1e-8)


def build_model(cfg, num_sensors):
    """
    Rebuild the same model structure as used in training.
    IMPORTANT:
    The architecture here must match the training configuration exactly.
    """
    output_transform = apply_boundary_output_transform if cfg.use_output_transform else None

    model = DeepONetBoundary(
        branch_input_dim=num_sensors,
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

    # build model once before loading weights
    dummy_u = tf.zeros((1, num_sensors), dtype=tf.float32)
    dummy_x = tf.zeros((1, 2), dtype=tf.float32)
    dummy_bc = tf.zeros((1, 4), dtype=tf.int32)
    _ = model([dummy_u, dummy_x, dummy_bc], training=False)

    return model


def make_branch_input(load_values_on_sensors, num_query_points):
    """
    load_values_on_sensors: shape (num_sensors,)
    return: shape (num_query_points, num_sensors)
    """
    return np.repeat(load_values_on_sensors[None, :], num_query_points, axis=0).astype(np.float32)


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

    For GRF loads, this is a sine-series reference solution rather than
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


def plot_results(X_grid, Y_grid, w_true, w_pred, title_prefix, save_path=None):
    """
    Plot reference solution, prediction, and absolute error.
    """
    abs_err = np.abs(w_true - w_pred)

    # Use the same color range for reference and prediction.
    vmin = min(np.min(w_true), np.min(w_pred))
    vmax = max(np.max(w_true), np.max(w_pred))

    fig, axs = plt.subplots(1, 3, figsize=(16, 5))

    c1 = axs[0].contourf(
        X_grid,
        Y_grid,
        w_true,
        levels=50,
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )
    axs[0].set_title(f"{title_prefix} - Reference Solution")
    plt.colorbar(c1, ax=axs[0])

    c2 = axs[1].contourf(
        X_grid,
        Y_grid,
        w_pred,
        levels=50,
        cmap="jet",
        vmin=vmin,
        vmax=vmax,
    )
    axs[1].set_title(f"{title_prefix} - Predicted Solution")
    plt.colorbar(c2, ax=axs[1])

    c3 = axs[2].contourf(
        X_grid,
        Y_grid,
        abs_err,
        levels=50,
        cmap="hot",
    )
    axs[2].set_title(f"{title_prefix} - Absolute Error")
    plt.colorbar(c3, ax=axs[2])

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    plt.show()


def plot_load_field(sensor_points, q_sensor, cfg, save_path=None):
    """
    Plot the saved GRF load field on the branch sensor points.
    This is only for checking whether the loaded q_train_raw is correct.
    """
    n = cfg.num_points_per_axis

    if q_sensor.shape[0] == n * n:
        q_grid = q_sensor.reshape(n, n)

        fig, ax = plt.subplots(1, 1, figsize=(5, 4))
        c = ax.contourf(q_grid, levels=50, cmap="jet")
        ax.set_title("Saved GRF load on branch sensor points")
        plt.colorbar(c, ax=ax)
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=300)

        plt.show()
    else:
        print(
            "Skip load contour plot because q_sensor cannot be reshaped to "
            f"({n}, {n}). q_sensor.shape={q_sensor.shape}"
        )


def main():
    cfg = Config()
    set_seed(cfg.seed)

    # =========================
    # 0. paths
    # =========================
    save_dir = cfg.save_dir

    # 评估服务器训练时保存的哪个数据集
    # 单个 GRF 过拟合测试建议用 train
    split = "train"
    sample_index = 0

    test_dir = os.path.join(save_dir, "test_saved_grf")
    os.makedirs(test_dir, exist_ok=True)

    weight_path = os.path.join(save_dir, "best_val_weights")
    normalizer_path = os.path.join(save_dir, "u_normalizer.pkl")

    q_path = os.path.join(save_dir, f"q_{split}_raw.npy")
    ls_path = os.path.join(save_dir, f"ls_{split}.npy")

    # 优先读取服务器训练时保存的 branch sensor points
    saved_sensor_path = os.path.join(save_dir, "branch_sensor_points.npy")

    # =========================
    # 1. load saved data
    # =========================
    if not os.path.exists(q_path):
        raise FileNotFoundError(
            f"Cannot find {q_path}. "
            f"Please save q_{split}_raw.npy during training."
        )

    if not os.path.exists(normalizer_path):
        raise FileNotFoundError(
            f"Cannot find {normalizer_path}. "
            "Please save u_normalizer.pkl during training."
        )

    q_raw = np.load(q_path)
    q_sensor = q_raw[sample_index].astype(np.float32)

    if os.path.exists(ls_path):
        ls = np.load(ls_path)
        ell = float(ls[sample_index])
    else:
        ell = np.nan

    if os.path.exists(saved_sensor_path):
        sensor_points = np.load(saved_sensor_path).astype(np.float32)
        print("Loaded saved branch sensor points:", saved_sensor_path)
    else:
        print(
            "WARNING: branch_sensor_points.npy not found. "
            "Fallback to generate_interior_points(). "
            "This may be inconsistent with server training."
        )
        sensor_points = generate_interior_points(
            a=cfg.a,
            b=cfg.b,
            num_points_per_axis=cfg.num_points_per_axis,
        )

    num_sensors = sensor_points.shape[0]

    if q_sensor.shape[0] != num_sensors:
        raise ValueError(
            "Mismatch between q_sensor and sensor_points:\n"
            f"q_sensor.shape[0] = {q_sensor.shape[0]}\n"
            f"sensor_points.shape[0] = {num_sensors}\n"
            "Please check whether the local evaluation uses the same points "
            "as the server training."
        )

    print("\nLoaded saved GRF sample:")
    print("  save_dir =", os.path.abspath(save_dir))
    print("  split =", split)
    print("  sample_index =", sample_index)
    print("  ell =", ell)
    print("  q_raw shape =", q_raw.shape)
    print("  sensor_points shape =", sensor_points.shape)
    print("  num_sensors =", num_sensors)

    print("\nLoad statistics:")
    print(f"  q_min  = {np.min(q_sensor):.6e}")
    print(f"  q_max  = {np.max(q_sensor):.6e}")
    print(f"  q_mean = {np.mean(q_sensor):.6e}")
    print(f"  q_std  = {np.std(q_sensor):.6e}")
    print(f"  q_rms  = {np.sqrt(np.mean(q_sensor ** 2)):.6e}")

    # Save and plot the load field for checking
    np.save(os.path.join(test_dir, "q_sensor.npy"), q_sensor)
    plot_load_field(
        sensor_points=sensor_points,
        q_sensor=q_sensor,
        cfg=cfg,
        save_path=os.path.join(test_dir, "saved_grf_load.png"),
    )

    # =========================
    # 2. query grid: trunk input
    # =========================
    a, b = cfg.a, cfg.b
    D = cfg.D

    m = 81
    x = np.linspace(0, a, m)
    y = np.linspace(0, b, m)
    X_grid, Y_grid = np.meshgrid(x, y)

    trunk_input = np.vstack([X_grid.ravel(), Y_grid.ravel()]).T.astype(np.float32)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    # =========================
    # 3. build reference solution for saved GRF
    # =========================
    w_true = solve_ssss_plate_by_sine_lstsq(
        sensor_points=sensor_points,
        q_sensor=q_sensor,
        X_eval=X_grid,
        Y_eval=Y_grid,
        a=a,
        b=b,
        D=D,
        num_terms=50,
    )

    # =========================
    # 4. branch input and normalization
    # =========================
    branch_input = make_branch_input(
        load_values_on_sensors=q_sensor,
        num_query_points=trunk_input.shape[0],
    )

    u_normalizer = joblib.load(normalizer_path)

    # 只 transform，不要 fit
    branch_input = u_normalizer.transform(branch_input).astype(np.float32)

    # =========================
    # 5. build and load model
    # =========================
    model = build_model(cfg, num_sensors=num_sensors)

    print("\nLoading checkpoint:", weight_path)
    model.load_weights(weight_path)

    # fixed boundary: SSSS
    # 如果你的训练中 0 表示 simply supported，这里就是 [0,0,0,0]
    # 如果你的编码不是这样，需要改成和训练一致
    bc = tf.constant([[0, 0, 0, 0]] * trunk_input.shape[0], dtype=tf.int32)

    # =========================
    # 6. predict
    # =========================
    pred = model(
        [
            tf.convert_to_tensor(branch_input, dtype=tf.float32),
            trunk_tensor,
            bc,
        ],
        training=False,
    )

    w_pred = pred.numpy().reshape(m, m)

    # =========================
    # 7. metrics
    # =========================
    rel_l2 = relative_l2_error(w_pred, w_true)
    rmse_value = np.sqrt(np.mean((w_pred - w_true) ** 2))

    true_peak = np.max(np.abs(w_true))
    pred_peak = np.max(np.abs(w_pred))
    peak_ratio = pred_peak / (true_peak + 1e-12)

    true_norm = np.linalg.norm(w_true.ravel())
    pred_norm = np.linalg.norm(w_pred.ravel())
    norm_ratio = pred_norm / (true_norm + 1e-12)

    true_rms = np.sqrt(np.mean(w_true ** 2))
    pred_rms = np.sqrt(np.mean(w_pred ** 2))

    print("\nSaved GRF evaluation result:")
    print(f"  Relative L2 error = {rel_l2:.6e}")
    print(f"  RMSE              = {rmse_value:.6e}")
    print(f"  true_peak         = {true_peak:.6e}")
    print(f"  pred_peak         = {pred_peak:.6e}")
    print(f"  peak_ratio        = {peak_ratio:.6e}")
    print(f"  true_norm         = {true_norm:.6e}")
    print(f"  pred_norm         = {pred_norm:.6e}")
    print(f"  norm_ratio        = {norm_ratio:.6e}")
    print(f"  true_rms          = {true_rms:.6e}")
    print(f"  pred_rms          = {pred_rms:.6e}")

    # =========================
    # 8. save data and metrics
    # =========================
    np.save(os.path.join(test_dir, "X_grid.npy"), X_grid)
    np.save(os.path.join(test_dir, "Y_grid.npy"), Y_grid)
    np.save(os.path.join(test_dir, "w_true_saved_grf.npy"), w_true)
    np.save(os.path.join(test_dir, "w_pred_saved_grf.npy"), w_pred)
    np.save(os.path.join(test_dir, "abs_error_saved_grf.npy"), np.abs(w_true - w_pred))

    with open(os.path.join(test_dir, "metrics_saved_grf.txt"), "w", encoding="utf-8") as f:
        f.write("Saved GRF evaluation\n")
        f.write(f"split = {split}\n")
        f.write(f"sample_index = {sample_index}\n")
        f.write(f"ell = {ell}\n\n")

        f.write("Load statistics:\n")
        f.write(f"q_min  = {np.min(q_sensor):.6e}\n")
        f.write(f"q_max  = {np.max(q_sensor):.6e}\n")
        f.write(f"q_mean = {np.mean(q_sensor):.6e}\n")
        f.write(f"q_std  = {np.std(q_sensor):.6e}\n")
        f.write(f"q_rms  = {np.sqrt(np.mean(q_sensor ** 2)):.6e}\n\n")

        f.write("Evaluation metrics:\n")
        f.write(f"Relative L2 error = {rel_l2:.6e}\n")
        f.write(f"RMSE              = {rmse_value:.6e}\n")
        f.write(f"true_peak         = {true_peak:.6e}\n")
        f.write(f"pred_peak         = {pred_peak:.6e}\n")
        f.write(f"peak_ratio        = {peak_ratio:.6e}\n")
        f.write(f"true_norm         = {true_norm:.6e}\n")
        f.write(f"pred_norm         = {pred_norm:.6e}\n")
        f.write(f"norm_ratio        = {norm_ratio:.6e}\n")
        f.write(f"true_rms          = {true_rms:.6e}\n")
        f.write(f"pred_rms          = {pred_rms:.6e}\n")

    # =========================
    # 9. plot: reference, prediction, absolute error
    # =========================
    if np.isnan(ell):
        title_prefix = "Saved GRF load"
    else:
        title_prefix = f"Saved GRF load, l={ell:.2f}"

    plot_results(
        X_grid=X_grid,
        Y_grid=Y_grid,
        w_true=w_true,
        w_pred=w_pred,
        title_prefix=title_prefix,
        save_path=os.path.join(test_dir, "saved_grf_reference_prediction_error.pdf"),
    )

    plot_results(
        X_grid=X_grid,
        Y_grid=Y_grid,
        w_true=w_true,
        w_pred=w_pred,
        title_prefix=title_prefix,
        save_path=os.path.join(test_dir, "saved_grf_reference_prediction_error.png"),
    )

    print("\nSaved results to:", os.path.abspath(test_dir))


if __name__ == "__main__":
    main()