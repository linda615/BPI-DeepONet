import argparse
import os
import re

import numpy as np
from scipy.interpolate import griddata


FILENAME_RE = re.compile(r"test_sample_(\d{4})_([A-Z]+)_w\.(csv|txt)$", re.IGNORECASE)


def read_comsol_export(path):
    rows = []
    header = None

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("%"):
                header = line
                continue

            parts = [p.strip() for p in re.split(r"[,\s]+", line) if p.strip()]
            if len(parts) < 3:
                continue

            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[-1])])
            except ValueError:
                continue

    if not rows:
        raise ValueError(f"No numeric x,y,w rows found in {path}")

    return np.asarray(rows, dtype=np.float64), header


def interpolate_to_grid(data, grid_size, a, b, method):
    x = np.linspace(0.0, a, grid_size)
    y = np.linspace(0.0, b, grid_size)
    X, Y = np.meshgrid(x, y)

    points = data[:, :2]
    values = data[:, 2]

    W = griddata(points, values, (X, Y), method=method)

    if np.any(~np.isfinite(W)):
        W_nearest = griddata(points, values, (X, Y), method="nearest")
        W = np.where(np.isfinite(W), W, W_nearest)

    return X, Y, W.astype(np.float32)


def convert_one(path, out_root, grid_size, a, b, method, sign):
    name = os.path.basename(path)
    match = FILENAME_RE.search(name)
    if match is None:
        raise ValueError(
            "Cannot infer sample and BC from filename. Expected like "
            "test_sample_0054_CCCC_w.csv"
        )

    sample = int(match.group(1))
    bc_name = match.group(2).upper()

    data, _ = read_comsol_export(path)
    X, Y, W = interpolate_to_grid(data, grid_size=grid_size, a=a, b=b, method=method)
    W = sign * W

    out_dir = os.path.join(out_root, "test", f"sample_{sample:04d}_{bc_name}")
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, "w_true.npy"), W)
    np.save(os.path.join(out_dir, "X_grid.npy"), X.astype(np.float32))
    np.save(os.path.join(out_dir, "Y_grid.npy"), Y.astype(np.float32))

    return {
        "sample_index": sample,
        "bc_name": bc_name,
        "source": os.path.abspath(path),
        "out_dir": os.path.abspath(out_dir),
        "num_nodes": int(data.shape[0]),
        "grid_size": int(grid_size),
        "w_min": float(np.min(W)),
        "w_max": float(np.max(W)),
        "w_peak": float(np.max(np.abs(W))),
    }


def main():
    parser = argparse.ArgumentParser(description="Convert COMSOL exported displacement to w_true.npy.")
    parser.add_argument("paths", nargs="+", help="COMSOL exported CSV/TXT files or directories.")
    parser.add_argument("--out-root", default="comsol_reference/reference_fem_candidate")
    parser.add_argument("--grid-size", type=int, default=81)
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--b", type=float, default=1.0)
    parser.add_argument("--method", choices=["linear", "cubic", "nearest"], default="linear")
    parser.add_argument("--sign", type=float, default=1.0, help="Use -1 if COMSOL sign is opposite.")
    args = parser.parse_args()

    files = []
    for p in args.paths:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                for name in names:
                    if FILENAME_RE.search(name):
                        files.append(os.path.join(root, name))
        else:
            files.append(p)

    for path in files:
        info = convert_one(
            path=path,
            out_root=args.out_root,
            grid_size=args.grid_size,
            a=args.a,
            b=args.b,
            method=args.method,
            sign=args.sign,
        )
        print(info)


if __name__ == "__main__":
    main()
