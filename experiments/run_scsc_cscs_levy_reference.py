import argparse
import csv
import json
import os

import numpy as np

from config.default_config import Config
from validation.truth_series import solve_opposite_ss_plate_by_levy_fd


PROJECT_BC_NAME_MAP = {
    (0, 0, 0, 0): "SSSS",
    (1, 1, 1, 1): "CCCC",
    (0, 1, 0, 1): "SCSC",
    (1, 0, 1, 0): "CSCS",
    (0, 0, 1, 1): "SSCC",
    (1, 1, 0, 0): "CCSS",
}


OPPOSITE_SS_LEVY_BC = {
    # SCSC in the opposite-edge Levy convention:
    # bottom/top are simply supported, left/right are clamped.
    "SCSC": (0, 0, 1, 1),
    # CSCS in the opposite-edge Levy convention:
    # left/right are simply supported, bottom/top are clamped.
    "CSCS": (1, 1, 0, 0),
}


def load_config(run_dir):
    cfg = Config()
    snapshot_path = os.path.join(run_dir, "config_snapshot.json")
    if os.path.exists(snapshot_path):
        with open(snapshot_path, "r", encoding="utf-8") as f:
            values = json.load(f)
        for key, value in values.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    return cfg


def make_eval_grid(a, b, grid_size):
    x = np.linspace(0.0, a, grid_size, dtype=np.float32)
    y = np.linspace(0.0, b, grid_size, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    return X, Y


def project_bc_name(bc):
    return PROJECT_BC_NAME_MAP.get(tuple(int(v) for v in bc), str(tuple(int(v) for v in bc)))


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "sample_index",
        "load_id",
        "project_bc_name",
        "project_bc_tuple",
        "levy_bc_tuple_used",
        "note",
        "w_min",
        "w_max",
        "w_peak",
        "out_dir",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate Levy-FD references for labels SCSC/CSCS using an opposite "
            "simply-supported edge convention."
        )
    )
    parser.add_argument("--run-dir", default="outputs_mixed_bc - best")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--out-dir",
        default="comsol_reference/reference_levy_opposite_ss",
        help="Output root. This intentionally differs from FEM reference_fem.",
    )
    parser.add_argument("--grid-size", type=int, default=81)
    parser.add_argument("--num-terms", type=int, default=31)
    parser.add_argument("--num-ode-points", type=int, default=161)
    parser.add_argument("--stencil-size", type=int, default=7)
    parser.add_argument("--bc", nargs="+", default=["SCSC", "CSCS"])
    parser.add_argument(
        "--samples",
        nargs="*",
        type=int,
        default=None,
        help="Optional sample indices. If omitted, all matching SCSC/CSCS samples are used.",
    )
    args = parser.parse_args()

    cfg = load_config(args.run_dir)
    sensor_points = np.load(os.path.join(args.run_dir, "branch_sensor_points.npy"))
    q_raw = np.load(os.path.join(args.run_dir, f"q_{args.split}_raw.npy"))
    bc_all = np.load(os.path.join(args.run_dir, f"bc_{args.split}.npy"))
    load_id_path = os.path.join(args.run_dir, f"{args.split}_load_id.npy")
    load_ids = (
        np.load(load_id_path)
        if os.path.exists(load_id_path)
        else np.arange(len(q_raw), dtype=np.int32)
    )

    X_eval, Y_eval = make_eval_grid(cfg.a, cfg.b, args.grid_size)
    wanted = set(args.bc)
    sample_filter = set(args.samples) if args.samples is not None else None

    rows = []
    for i, (q_i, bc_i) in enumerate(zip(q_raw, bc_all)):
        if sample_filter is not None and i not in sample_filter:
            continue

        project_name = project_bc_name(bc_i)
        if project_name not in wanted:
            continue

        levy_bc = OPPOSITE_SS_LEVY_BC[project_name]
        w_ref = solve_opposite_ss_plate_by_levy_fd(
            sensor_points=sensor_points,
            q_sensor=q_i,
            X_eval=X_eval,
            Y_eval=Y_eval,
            a=cfg.a,
            b=cfg.b,
            D=cfg.D,
            bc=levy_bc,
            num_terms=args.num_terms,
            num_ode_points=args.num_ode_points,
            stencil_size=args.stencil_size,
        )

        sample_dir = os.path.join(
            args.out_dir,
            args.split,
            f"sample_{i:04d}_{project_name}",
        )
        os.makedirs(sample_dir, exist_ok=True)
        np.save(os.path.join(sample_dir, "w_true.npy"), w_ref.astype(np.float32))

        note = (
            "Levy-FD generated with opposite S-S edges. "
            "For the current project bc order [bottom, top, left, right], "
            "SCSC/CSCS have adjacent S edges, so this is an opposite-edge "
            "Levy reference for the label convention, not the project's "
            "adjacent-edge physical BC."
        )
        rows.append(
            {
                "sample_index": i,
                "load_id": int(load_ids[i]),
                "project_bc_name": project_name,
                "project_bc_tuple": tuple(int(v) for v in bc_i),
                "levy_bc_tuple_used": levy_bc,
                "note": note,
                "w_min": float(np.min(w_ref)),
                "w_max": float(np.max(w_ref)),
                "w_peak": float(np.max(np.abs(w_ref))),
                "out_dir": os.path.abspath(sample_dir),
            }
        )

    manifest_path = os.path.join(args.out_dir, args.split, "manifest.csv")
    write_rows(manifest_path, rows)

    print(f"Generated {len(rows)} Levy-FD references.")
    print("Manifest:", os.path.abspath(manifest_path))
    if rows:
        peaks = np.array([r["w_peak"] for r in rows], dtype=np.float64)
        print(
            "w_peak summary:",
            {
                "min": float(np.min(peaks)),
                "mean": float(np.mean(peaks)),
                "max": float(np.max(peaks)),
            },
        )


if __name__ == "__main__":
    main()
