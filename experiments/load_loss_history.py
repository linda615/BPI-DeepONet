import os
import numpy as np
from config.default_config import Config
import matplotlib.pyplot as plt


#D:/Program/Anaconda/envs/TF2.x/python.exe -m experiments.load_loss_history

def load_loss_history(file_path):
    """
    Load loss_history.npy.
    Supports dict-like npy saved by np.save(path, dict).
    """
    data = np.load(file_path, allow_pickle=True)

    # Case 1: saved as dictionary
    if isinstance(data, np.ndarray) and data.shape == ():
        data = data.item()

    return data


def moving_average(x, window=1):
    """
    Smooth curve by moving average.
    Set window=1 to disable smoothing.
    """
    x = np.asarray(x, dtype=float)
    if window <= 1:
        return x

    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def plot_loss_history(
    file_path="loss_history.npy",
    save_path="mixed_bc_loss_history",
    smooth_window=1,
    max_epoch=None,
    val_every=100,
):
    loss_history = load_loss_history(file_path)

    print("Loaded loss history type:", type(loss_history))

    if not isinstance(loss_history, dict):
        raise TypeError(
            f"Expected loss_history to be a dict, but got {type(loss_history)}."
        )

    print("Available keys:", list(loss_history.keys()))

    required_keys = ["train_total", "train_pde", "train_bc"]

    for key in required_keys:
        if key not in loss_history:
            raise KeyError(
                f"Required key '{key}' not found. Available keys are: {list(loss_history.keys())}"
            )

    train_total = np.asarray(loss_history["train_total"], dtype=float)
    train_pde = np.asarray(loss_history["train_pde"], dtype=float)
    train_bc = np.asarray(loss_history["train_bc"], dtype=float)

    if max_epoch is not None:
        train_total = train_total[:max_epoch]
        train_pde = train_pde[:max_epoch]
        train_bc = train_bc[:max_epoch]

    train_epochs = np.arange(1, len(train_total) + 1)

    plt.figure(figsize=(7.2, 5.0))

    curves = {
        "Train total loss": train_total,
        "Train PDE loss": train_pde,
        "Train BC loss": train_bc,
    }

    for label, values in curves.items():
        values = np.asarray(values, dtype=float)
        values = np.maximum(values, 1e-30)

        values_smooth = moving_average(values, smooth_window)

        if smooth_window > 1:
            epochs = train_epochs[smooth_window - 1:]
        else:
            epochs = train_epochs

        plt.plot(epochs, values_smooth, label=label, linewidth=1.8)

    # 验证总损失：只在 val_every 时记录一次
    if "val_total" in loss_history and len(loss_history["val_total"]) > 0:
        val_total = np.asarray(loss_history["val_total"], dtype=float)

        val_epochs = np.arange(
            val_every,
            val_every * len(val_total) + 1,
            val_every,
        )

        if max_epoch is not None:
            mask = val_epochs <= max_epoch
            val_epochs = val_epochs[mask]
            val_total = val_total[mask]

        val_total = np.maximum(val_total, 1e-30)

        plt.plot(
            val_epochs,
            val_total,
            marker="o",
            linestyle="--",
            linewidth=1.5,
            markersize=4,
            label="Validation total loss",
        )

    # 学习率衰减位置
    lr_boundaries_epoch = [600, 1200, 1800]
    x_max = len(train_total)

    for e in lr_boundaries_epoch:
        if e <= x_max:
            plt.axvline(
                x=e,
                linestyle="--",
                linewidth=1.0,
                alpha=0.6,
            )

    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xlim(1, x_max)
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)
    plt.tight_layout()

    plt.savefig(f"{save_path}.pdf", bbox_inches="tight")
    plt.savefig(f"{save_path}.png", dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved: {save_path}.pdf")
    print(f"Saved: {save_path}.png")
     


if __name__ == "__main__":
    cfg = Config()
    save_dir = cfg.save_dir
    file_path = os.path.join(save_dir, "loss_history_epoch_1000.npy")  # 修改为你的保存路径
    save_path = os.path.join(save_dir, "mixed_bc_loss_history")  # 修改为你的保存路径
    plot_loss_history(
        file_path=file_path,
        save_path=save_path,
        smooth_window=5,
        max_epoch=1000,
        val_every=100,
    )