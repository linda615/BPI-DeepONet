import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config.default_config import Config
from data.dataset import generate_interior_points, set_seed
from models.deeponet_boundary import DeepONetBoundary
from physics.loss import apply_boundary_output_transform

#D:/Program/Anaconda/envs/TF2.x/python.exe -m experiments.evaluate_models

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
        use_bem=True,               # 改成和训练一致
        use_mixing=cfg.use_mixing,  # 改成和训练一致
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


def plot_results(X_grid, Y_grid, w_true, w_pred, title_prefix, save_path=None):
    fig, axs = plt.subplots(1, 3, figsize=(16, 5))

    c1 = axs[0].contourf(X_grid, Y_grid, w_true, levels=50, cmap="jet")
    axs[0].set_title(f"{title_prefix} - Analytical Solution")
    plt.colorbar(c1, ax=axs[0])

    c2 = axs[1].contourf(X_grid, Y_grid, w_pred, levels=50, cmap="jet")
    axs[1].set_title(f"{title_prefix} - Predicted Solution")
    plt.colorbar(c2, ax=axs[1])

    abs_err = np.abs(w_true - w_pred)
    c3 = axs[2].contourf(X_grid, Y_grid, abs_err, levels=50, cmap="hot")
    axs[2].set_title(f"{title_prefix} - Absolute Error")
    plt.colorbar(c3, ax=axs[2])

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()



def analytical_uniform_solution(X, Y, a, b, D, q0=1.0, num_terms=25):
    """
    四边简支方板均布载荷解析解，双正弦级数。
    """
    w = np.zeros_like(X, dtype=np.float64)

    for m_ in range(1, 2 * num_terms, 2):
        for n_ in range(1, 2 * num_terms, 2):
            coef = 16.0 * q0 / (
                np.pi**6
                * D
                * m_
                * n_
                * ((m_ / a) ** 2 + (n_ / b) ** 2) ** 2
            )

            w += coef * np.sin(m_ * np.pi * X / a) * np.sin(n_ * np.pi * Y / b)

    return w.astype(np.float32)


def analytical_sine_solution(X, Y, a, b, D, mode_m=1, mode_n=1, q0=1.0):
    """
    q(x,y)=q0 sin(m*pi*x/a) sin(n*pi*y/b) 对应的四边简支板解析解。
    """
    denom = (
        np.pi**4
        * D
        * ((mode_m / a) ** 2 + (mode_n / b) ** 2) ** 2
    )

    w = (
        q0 / denom
        * np.sin(mode_m * np.pi * X / a)
        * np.sin(mode_n * np.pi * Y / b)
    )

    return w.astype(np.float32)

def load_values_on_points(points, case_name):
    """
    在 branch sensor points 上生成不同源项。
    """
    x = points[:, 0]
    y = points[:, 1]

    if case_name == "uniform":
        return np.ones(points.shape[0], dtype=np.float32)

    elif case_name == "sine_11":
        return (
            np.sin(np.pi * x)
            * np.sin(np.pi * y)
        ).astype(np.float32)

    elif case_name == "sine_21":
        return (
            np.sin(2.0 * np.pi * x)
            * np.sin(np.pi * y)
        ).astype(np.float32)

    elif case_name == "sine_12":
        return (
            np.sin(np.pi * x)
            * np.sin(2.0 * np.pi * y)
        ).astype(np.float32)

    else:
        raise ValueError(f"Unknown case_name: {case_name}")


def true_solution_on_grid(X_grid, Y_grid, cfg, case_name):
    """
    在评估网格上生成对应解析解。
    """
    if case_name == "uniform":
        return analytical_uniform_solution(
            X=X_grid,
            Y=Y_grid,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            q0=1.0,
            num_terms=25,
        )

    elif case_name == "sine_11":
        return analytical_sine_solution(
            X=X_grid,
            Y=Y_grid,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            mode_m=1,
            mode_n=1,
            q0=1.0,
        )

    elif case_name == "sine_21":
        return analytical_sine_solution(
            X=X_grid,
            Y=Y_grid,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            mode_m=2,
            mode_n=1,
            q0=1.0,
        )

    elif case_name == "sine_12":
        return analytical_sine_solution(
            X=X_grid,
            Y=Y_grid,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            mode_m=1,
            mode_n=2,
            q0=1.0,
        )

    else:
        raise ValueError(f"Unknown case_name: {case_name}")


def main():
    cfg = Config()
    set_seed(cfg.seed)

    # =========================
    # 0. paths
    # =========================
    save_dir = cfg.save_dir
    test_dir = os.path.join(save_dir, "test_analytical")
    os.makedirs(test_dir, exist_ok=True)

    weight_path = os.path.join(save_dir, "best_val_weights")
    normalizer_path = os.path.join(save_dir, "u_normalizer.pkl")

    # =========================
    # 1. query grid (trunk input)
    # =========================
    a, b = cfg.a, cfg.b
    D = cfg.D
    p0 = 1.0
    q_value = 1.0

    m = 41
    x = np.linspace(0, a, m)
    y = np.linspace(0, b, m)
    X_grid, Y_grid = np.meshgrid(x, y)
    trunk_input = np.vstack([X_grid.ravel(), Y_grid.ravel()]).T.astype(np.float32)
    trunk_tensor = tf.convert_to_tensor(trunk_input, dtype=tf.float32)

    # =========================
    # 2. sensor points (same as training)
    # =========================
    sensor_points = generate_interior_points(
        a=cfg.a,
        b=cfg.b,
        num_points_per_axis=cfg.num_points_per_axis,
        
    )
    num_sensors = sensor_points.shape[0]

    # =========================
    # 3. construct analytical loads on sensors
    # =========================
    # uniform load
    uniform_sensor_values = np.ones(num_sensors, dtype=np.float32)

    # sine load: sin(pi x) sin(pi y)
    sine_sensor_values = (
        np.sin(np.pi * sensor_points[:, 0]) *
        np.sin(np.pi * sensor_points[:, 1])
    ).astype(np.float32)

    uniform_branch_input = make_branch_input(uniform_sensor_values, trunk_input.shape[0])
    sine_branch_input = make_branch_input(sine_sensor_values, trunk_input.shape[0])

    # =========================
    # 4. load normalizer and normalize branch input
    # =========================
    u_normalizer = joblib.load(normalizer_path)
    uniform_branch_input = u_normalizer.transform(uniform_branch_input).astype(np.float32)
    sine_branch_input = u_normalizer.transform(sine_branch_input).astype(np.float32)

    # =========================
    # 5. build and load model
    # =========================
    model = build_model(cfg, num_sensors=num_sensors)
    model.load_weights(weight_path)

    # fixed boundary: SSSS
    bc = tf.constant([[0, 0, 0, 0]] * trunk_input.shape[0], dtype=tf.int32)

        # =========================
    # 6. evaluate four source cases
    # =========================
    case_list = [
        ("uniform", "Uniform load"),
        ("sine_11", "Sine load (1,1)"),
        ("sine_21", "Sine load (2,1)"),
        ("sine_12", "Sine load (1,2)"),
    ]

    metrics = {}

    for case_name, title_prefix in case_list:
        # 1) branch 输入：必须在训练时同一套 sensor_points 上取值
        load_sensor_values = load_values_on_points(
            points=sensor_points,
            case_name=case_name,
        )

        branch_input = make_branch_input(
            load_values_on_sensors=load_sensor_values,
            num_query_points=trunk_input.shape[0],
        )

        # 2) 使用训练时保存的 normalizer
        branch_input = u_normalizer.transform(branch_input).astype(np.float32)

        # 3) 模型预测
        pred = model(
            [
                tf.convert_to_tensor(branch_input, dtype=tf.float32),
                trunk_tensor,
                bc,
            ],
            training=False,
        )

        w_pred = pred.numpy().reshape(m, m)

        # 4) 解析解
        w_true = true_solution_on_grid(
            X_grid=X_grid,
            Y_grid=Y_grid,
            cfg=cfg,
            case_name=case_name,
        )

        # 5) 误差
        rel_l2 = relative_l2_error(w_pred, w_true)
        rmse_value = np.sqrt(np.mean((w_pred - w_true) ** 2))

        true_peak = np.max(np.abs(w_true))
        pred_peak = np.max(np.abs(w_pred))
        peak_ratio = pred_peak / (true_peak + 1e-12)

        true_norm = np.linalg.norm(w_true.ravel())
        pred_norm = np.linalg.norm(w_pred.ravel())
        norm_ratio = pred_norm / (true_norm + 1e-12)

        metrics[case_name] = {
            "title": title_prefix,
            "relative_l2": rel_l2,
            "rmse": rmse_value,
            "true_peak": true_peak,
            "pred_peak": pred_peak,
            "peak_ratio": peak_ratio,
            "true_norm": true_norm,
            "pred_norm": pred_norm,
            "norm_ratio": norm_ratio,
        }

        print(f"{title_prefix} relative L2 error: {rel_l2:.6e}")
        print(f"  RMSE       = {rmse_value:.6e}")
        print(f"  true_peak  = {true_peak:.6e}")
        print(f"  pred_peak  = {pred_peak:.6e}")
        print(f"  peak_ratio = {peak_ratio:.6e}")
        print(f"  norm_ratio = {norm_ratio:.6e}")

        # 6) 保存数据
        np.save(os.path.join(test_dir, f"w_true_{case_name}.npy"), w_true)
        np.save(os.path.join(test_dir, f"w_pred_{case_name}.npy"), w_pred)

        # 7) 画图
        plot_results(
            X_grid,
            Y_grid,
            w_true,
            w_pred,
            title_prefix,
            save_path=os.path.join(test_dir, f"{case_name}_comparison.pdf"),
        )

    # =========================
    # 7. save grid and metrics
    # =========================
    np.save(os.path.join(test_dir, "x_grid.npy"), X_grid)
    np.save(os.path.join(test_dir, "y_grid.npy"), Y_grid)

    with open(os.path.join(test_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        for case_name, item in metrics.items():
            f.write(f"{item['title']}\n")
            f.write(f"  relative L2 error = {item['relative_l2']:.6e}\n")
            f.write(f"  RMSE              = {item['rmse']:.6e}\n")
            f.write(f"  true_peak         = {item['true_peak']:.6e}\n")
            f.write(f"  pred_peak         = {item['pred_peak']:.6e}\n")
            f.write(f"  peak_ratio        = {item['peak_ratio']:.6e}\n")
            f.write(f"  norm_ratio        = {item['norm_ratio']:.6e}\n\n")


if __name__ == "__main__":
    main()