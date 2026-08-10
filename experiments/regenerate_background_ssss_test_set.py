import argparse
import json
import os
import shutil
from dataclasses import asdict

import numpy as np

from config.default_config import Config
from data.dataset import generate_fixed_boundary_conditions, generate_load_data_stratified
from main import make_background_grf_load


TEST_FILES = {
    "q_test_grf_raw.npy",
    "g_test_tilde.npy",
    "q_test_raw.npy",
    "u_test_branch.npy",
    "bc_test.npy",
    "ls_test.npy",
    "w_test_true.npy",
}


def load_config_from_run(run_dir):
    cfg = Config()
    snapshot_path = os.path.join(run_dir, "config_snapshot.json")
    if os.path.exists(snapshot_path):
        with open(snapshot_path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        for key, value in snapshot.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
    return cfg


def copy_run_dir(source_dir, out_dir, overwrite=False):
    source_dir = os.path.abspath(source_dir)
    out_dir = os.path.abspath(out_dir)

    if source_dir == out_dir:
        return

    if os.path.exists(out_dir):
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {out_dir}. "
                "Use --overwrite to replace its generated test files."
            )
        shutil.rmtree(out_dir)
        shutil.copytree(source_dir, out_dir)
    else:
        shutil.copytree(source_dir, out_dir)


def remove_stale_test_files(out_dir):
    for name in TEST_FILES:
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            os.remove(path)


def load_existing_test_arrays(source_dir):
    paths = {
        "q_test_grf_raw": os.path.join(source_dir, "q_test_grf_raw.npy"),
        "g_test_tilde": os.path.join(source_dir, "g_test_tilde.npy"),
        "q_test_raw": os.path.join(source_dir, "q_test_raw.npy"),
        "u_test_branch": os.path.join(source_dir, "u_test_branch.npy"),
        "bc_test": os.path.join(source_dir, "bc_test.npy"),
        "ls_test": os.path.join(source_dir, "ls_test.npy"),
    }

    if not all(os.path.exists(path) for path in paths.values()):
        return None

    return {name: np.load(path) for name, path in paths.items()}


def generate_background_test_arrays(cfg, sensor_points, num_samples, seed):
    q_test_grf_raw, _, ls_test = generate_load_data_stratified(
        cfg,
        num_samples=num_samples,
        sensor_points=sensor_points,
        seed=seed,
        l_values=cfg.l_values,
        ratios=cfg.test_l_ratios,
        shuffle=True,
    )

    q_test_raw, g_test_tilde = make_background_grf_load(
        q_test_grf_raw,
        q0=cfg.background_q0,
        alpha=cfg.background_alpha,
        clip_positive=cfg.background_clip_positive,
    )

    u_test_branch = (q_test_raw / cfg.background_q0).astype(np.float32)
    bc_test = generate_fixed_boundary_conditions(
        num_samples,
        bc=(0, 0, 0, 0),
    ).astype(np.int32)

    return {
        "q_test_grf_raw": q_test_grf_raw.astype(np.float32),
        "g_test_tilde": g_test_tilde.astype(np.float32),
        "q_test_raw": q_test_raw.astype(np.float32),
        "u_test_branch": u_test_branch.astype(np.float32),
        "bc_test": bc_test,
        "ls_test": ls_test.astype(np.float32),
    }


def concatenate_test_arrays(existing, extra):
    if existing is None:
        return extra
    return {
        name: np.concatenate([existing[name], extra[name]], axis=0)
        for name in extra
    }


def regenerate_test_set(
    source_dir,
    out_dir,
    num_test_samples,
    overwrite=False,
    preserve_existing=True,
    append_seed_offset=100000,
):
    source_dir = os.path.abspath(source_dir)
    out_dir = os.path.abspath(out_dir)

    copy_run_dir(source_dir, out_dir, overwrite=overwrite)
    cfg = load_config_from_run(source_dir)
    cfg.num_test_samples = int(num_test_samples)
    cfg.save_dir = out_dir

    sensor_path = os.path.join(out_dir, "branch_sensor_points.npy")
    if not os.path.exists(sensor_path):
        raise FileNotFoundError(f"Missing sensor points: {sensor_path}")

    pde_points_np = np.load(sensor_path).astype(np.float32)

    existing = load_existing_test_arrays(source_dir) if preserve_existing else None
    existing_count = 0 if existing is None else int(existing["q_test_raw"].shape[0])

    if existing_count > cfg.num_test_samples:
        raise ValueError(
            f"Existing test set has {existing_count} samples, larger than requested "
            f"{cfg.num_test_samples}."
        )

    extra_count = cfg.num_test_samples - existing_count
    if extra_count > 0:
        extra = generate_background_test_arrays(
            cfg=cfg,
            sensor_points=pde_points_np,
            num_samples=extra_count,
            seed=cfg.test_seed + int(append_seed_offset),
        )
        arrays = concatenate_test_arrays(existing, extra)
    else:
        arrays = existing

    remove_stale_test_files(out_dir)
    for name, value in arrays.items():
        np.save(os.path.join(out_dir, f"{name}.npy"), value)

    with open(os.path.join(out_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=4, ensure_ascii=False)

    print(
        {
            "out_dir": out_dir,
            "num_test_samples": int(cfg.num_test_samples),
            "preserved_existing_samples": int(existing_count),
            "appended_samples": int(extra_count),
            "q_test_raw_shape": tuple(arrays["q_test_raw"].shape),
            "u_test_branch_shape": tuple(arrays["u_test_branch"].shape),
            "bc_test_shape": tuple(arrays["bc_test"].shape),
            "ls_test_shape": tuple(arrays["ls_test"].shape),
            "q_min": float(np.min(arrays["q_test_raw"])),
            "q_max": float(np.max(arrays["q_test_raw"])),
            "q_mean": float(np.mean(arrays["q_test_raw"])),
        }
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Copy an existing background-GRF SSSS run and regenerate only the "
            "saved test-set arrays with a different number of samples."
        )
    )
    parser.add_argument(
        "--source-dir",
        default="outputs_background_grf_multi-SSSS-best",
        help="Existing trained run directory.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs_background_grf_multi-SSSS-best-test50",
        help="Directory that will receive copied weights and regenerated test arrays.",
    )
    parser.add_argument("--num-test-samples", type=int, default=50)
    parser.add_argument(
        "--replace-all",
        action="store_true",
        help="Regenerate the full test set instead of preserving existing samples.",
    )
    parser.add_argument(
        "--append-seed-offset",
        type=int,
        default=100000,
        help="Seed offset used for newly appended independent samples.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    regenerate_test_set(
        source_dir=args.source_dir,
        out_dir=args.out_dir,
        num_test_samples=args.num_test_samples,
        overwrite=args.overwrite,
        preserve_existing=not args.replace_all,
        append_seed_offset=args.append_seed_offset,
    )


if __name__ == "__main__":
    main()
