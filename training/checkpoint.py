import os
import re
import numpy as np
import joblib

#专门管理保存
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_loss_history(loss_history, save_dir, epoch):
    path = os.path.join(save_dir, f"loss_history_epoch_{epoch}.npy")
    if isinstance(loss_history, dict):
        history_to_save = {
            key: np.asarray(value, dtype=np.float32)
            for key, value in loss_history.items()
        }
        np.save(path, history_to_save, allow_pickle=True)
    else:
        np.save(path, np.array(loss_history, dtype=np.float32))


def _latest_loss_history_path(save_dir):
    pattern = re.compile(r"loss_history_epoch_(\d+)\.npy$")
    candidates = []

    for filename in os.listdir(save_dir):
        match = pattern.match(filename)
        if match:
            candidates.append((int(match.group(1)), filename))

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"No loss_history_epoch_*.npy files found in {save_dir}"
        )

    _, filename = max(candidates, key=lambda item: item[0])
    return os.path.join(save_dir, filename)


def load_loss_history(path_or_dir, epoch=None):
    if os.path.isdir(path_or_dir):
        if epoch is None:
            path = _latest_loss_history_path(path_or_dir)
        else:
            path = os.path.join(path_or_dir, f"loss_history_epoch_{epoch}.npy")
    else:
        path = path_or_dir

    loaded = np.load(path, allow_pickle=True)

    if loaded.shape == () and isinstance(loaded.item(), dict):
        return {
            key: np.asarray(value, dtype=np.float32)
            for key, value in loaded.item().items()
        }

    return {"train_total": np.asarray(loaded, dtype=np.float32)}


def plot_loss_history(path_or_history, save_path=None, show=False):
    if isinstance(path_or_history, (str, os.PathLike)):
        history = load_loss_history(path_or_history)
        if save_path is None:
            if os.path.isdir(path_or_history):
                base_dir = path_or_history
            else:
                base_dir = os.path.dirname(path_or_history)
            save_path = os.path.join(base_dir, "loss_history.png")
    else:
        history = path_or_history

    import matplotlib.pyplot as plt

    curves = [
        ("train_total", "Total loss"),
        ("train_pde", "PDE loss"),
        ("train_bc", "BC loss"),
    ]

    plotted = False
    plt.figure(figsize=(8, 5))

    for key, label in curves:
        values = np.asarray(history.get(key, []), dtype=np.float32)
        if values.size == 0:
            continue

        epochs = np.arange(1, values.size + 1)
        plt.plot(epochs, values, label=label)
        plotted = True

    if not plotted:
        raise ValueError(
            "Loss history does not contain train_total, train_pde, or train_bc."
        )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()

    return save_path


def save_model_weights(model, save_dir, epoch):
    path = os.path.join(save_dir, f"weights_epoch_{epoch}")
    model.save_weights(path)


def save_normalizer(normalizer, save_dir, filename="u_normalizer.pkl"):
    path = os.path.join(save_dir, filename)
    joblib.dump(normalizer, path)
