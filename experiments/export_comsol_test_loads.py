import argparse
import csv
import os

import numpy as np


BC_NAME_MAP = {
    (0, 0, 0, 0): "SSSS",
    (1, 1, 1, 1): "CCCC",
    (0, 1, 0, 1): "SCSC",
    (1, 0, 1, 0): "CSCS",
    (0, 0, 1, 1): "SSCC",
    (1, 1, 0, 0): "CCSS",
}


def bc_to_name(bc):
    return BC_NAME_MAP.get(tuple(int(v) for v in bc), str(tuple(int(v) for v in bc)))


def write_load_csv(path, sensor_points, q_values, header=True, delimiter=","):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=delimiter)
        if header:
            writer.writerow(["x", "y", "q"])
        for (x, y), q in zip(sensor_points, q_values):
            writer.writerow([f"{float(x):.12e}", f"{float(y):.12e}", f"{float(q):.12e}"])


def write_eval_points(path, a, b, grid_size):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = np.linspace(0.0, a, grid_size)
    y = np.linspace(0.0, b, grid_size)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        for yy in y:
            for xx in x:
                writer.writerow([f"{float(xx):.12e}", f"{float(yy):.12e}"])


def main():
    parser = argparse.ArgumentParser(
        description="Export test loads as COMSOL interpolation tables."
    )
    parser.add_argument("--run-dir", default="outputs_mixed_bc - best")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--out-dir",
        default="comsol_reference/load_tables",
        help="Output directory for COMSOL CSV load tables.",
    )
    parser.add_argument(
        "--bc",
        nargs="+",
        default=["CCCC", "SCSC", "CSCS"],
        help="Boundary-condition names to export.",
    )
    parser.add_argument("--grid-size", type=int, default=81)
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--b", type=float, default=1.0)
    args = parser.parse_args()

    sensor_points = np.load(os.path.join(args.run_dir, "branch_sensor_points.npy"))
    q_raw = np.load(os.path.join(args.run_dir, f"q_{args.split}_raw.npy"))
    bc_all = np.load(os.path.join(args.run_dir, f"bc_{args.split}.npy"))
    load_id_path = os.path.join(args.run_dir, f"{args.split}_load_id.npy")
    load_ids = (
        np.load(load_id_path)
        if os.path.exists(load_id_path)
        else np.arange(len(q_raw), dtype=np.int32)
    )

    wanted = set(args.bc)
    rows = []

    for i, (q_i, bc_i) in enumerate(zip(q_raw, bc_all)):
        bc_name = bc_to_name(bc_i)
        if bc_name not in wanted:
            continue

        sample_dir = os.path.join(args.out_dir, args.split, f"sample_{i:04d}_{bc_name}")
        csv_path = os.path.join(sample_dir, "load_xyq.csv")
        txt_path = os.path.join(sample_dir, "load_xyq_no_header.txt")
        write_load_csv(csv_path, sensor_points, q_i, header=True, delimiter=",")
        write_load_csv(txt_path, sensor_points, q_i, header=False, delimiter=" ")

        rows.append(
            {
                "sample_index": i,
                "load_id": int(load_ids[i]),
                "bc_name": bc_name,
                "bc_tuple": tuple(int(v) for v in bc_i),
                "load_csv": os.path.abspath(csv_path),
                "load_txt": os.path.abspath(txt_path),
            }
        )

    manifest_path = os.path.join(args.out_dir, args.split, "manifest.csv")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["sample_index", "load_id", "bc_name", "bc_tuple", "load_csv", "load_txt"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_eval_points(
        os.path.join(args.out_dir, args.split, "eval_points_xy.csv"),
        a=args.a,
        b=args.b,
        grid_size=args.grid_size,
    )

    print(f"Exported {len(rows)} COMSOL load tables.")
    print("Manifest:", os.path.abspath(manifest_path))


if __name__ == "__main__":
    main()
