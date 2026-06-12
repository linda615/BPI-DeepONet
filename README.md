# Physics-informed DeepONet for Kirchhoff Plate Response Prediction

This repository contains the code and saved experimental results for a
physics-informed DeepONet model used to predict Kirchhoff plate deflection under
different load fields and boundary conditions.

The project includes:

- data generation utilities for random field, uniform, and sine loads
- DeepONet and boundary-aware DeepONet model definitions
- physics-informed residual and boundary-condition losses
- training scripts for fixed and mixed boundary-condition settings
- evaluation scripts for analytical/reference comparisons
- saved model weights, `.npy` arrays, metrics, and figures used during the
  ablation experiments

> Note: before public release, please replace the paper title, author
> information, and citation block below with the final manuscript information.

## Repository Structure

```text
.
+-- config/                       # Default experiment configuration
+-- data/                         # Dataset, load, and boundary-condition generation
+-- experiments/                  # Evaluation and ablation helper scripts
+-- models/                       # DeepONet model components
+-- physics/                      # PDE and boundary-condition loss functions
+-- training/                     # Optimizer, checkpoint, and training loops
+-- utils/                        # I/O, plotting, normalization, and seed utilities
+-- validation/                   # Reference/analytical solution solvers
+-- outputs*/                     # Saved experimental outputs and model weights
+-- main.py                       # Training entry for the fixed-boundary setting
+-- main_mixed_bc.py              # Training entry for mixed boundary conditions
+-- main_mixed_bc_M1.py           # Mixed-boundary ablation variant M1
+-- requirements.txt              # Python package requirements
```

## Problem Setting

The model predicts the transverse deflection field of a rectangular Kirchhoff
plate. The input load field is sampled at sensor points and passed through the
branch network, while spatial coordinates are passed through the trunk network.
For mixed boundary-condition experiments, boundary-condition codes are also
provided to the model.

The saved experiments include several boundary-condition types, for example:

- `SSSS`: four simply supported edges
- `CCCC`: four clamped edges
- `SSCC`: two simply supported and two clamped edges
- `CCSS`: two clamped and two simply supported edges
- `SCSC` / `CSCS`: alternating simply supported and clamped edges

The default geometric and physical parameters are defined in
`config/default_config.py`. Typical defaults are:

- plate size: `a = 1.0`, `b = 1.0`
- bending stiffness: `D = 1.0`
- Poisson ratio: `nu = 0.3`
- training samples: `300`
- validation samples: `60`
- test samples: `60`
- training epochs: `5000`
- load correlation length used in the saved mixed-boundary runs: `0.8`

## Environment

The code was developed with TensorFlow 2.x. A minimal environment can be
installed with:

```bash
pip install -r requirements.txt
```

The current `requirements.txt` contains:

```text
tensorflow>=2.10
numpy
scipy
scikit-learn
matplotlib
joblib
```

For reproducible publication results, it is recommended to record the exact
Python, TensorFlow, CUDA, cuDNN, and GPU/CPU versions used for the final runs.

## Training

Run the fixed-boundary experiment:

```bash
python main.py
```

Run the mixed-boundary experiment:

```bash
python main_mixed_bc.py
```

Run the M1 mixed-boundary ablation variant:

```bash
python main_mixed_bc_M1.py
```

The main hyperparameters and output directory are controlled by
`config/default_config.py`. During training, the scripts save configuration
snapshots, NumPy arrays, checkpoints, and training histories into the configured
`save_dir`.

## Evaluation

Evaluation scripts are provided in `experiments/`.

Examples:

```bash
python -m experiments.evaluate_saved_grf
python -m experiments.evaluate_models
python -m experiments.evaluate_mixed_bc_prediction
python -m experiments.evaluate_mixed_bc_prediction_M1
python -m experiments.evaluate_mixed_bc_prediction_M2
python -m experiments.evaluate_mixed_bc_prediction_M3
python -m experiments.evaluate_mixed_bc_prediction_M3a
```

For the saved mixed-boundary experiments, representative prediction summaries
are stored in files such as:

```text
outputs_mixed_bc_M1/mixed_bc_prediction_val/mixed_bc_prediction_val.csv
outputs_mixed_bc_M2/mixed_bc_prediction_val/mixed_bc_prediction_val.csv
outputs_mixed_bc_M3/mixed_bc_prediction_val/mixed_bc_prediction_val.csv
outputs_mixed_bc_M3a/mixed_bc_prediction_val/mixed_bc_prediction_val.csv
```

Each CSV contains fields such as sample index, load id, boundary-condition type,
predicted peak response, reference peak response when available, relative L2
error, RMSE, and maximum absolute error.

## Saved Outputs

The repository currently contains saved results from multiple runs:

| Directory | Description |
| --- | --- |
| `outputs/` | Baseline fixed-boundary outputs, analytical tests, and saved-GRF evaluation results |
| `outputs_background_grf_multi-SSSS-best/` | Saved best run for the SSSS background-GRF experiment |
| `outputs_mixed_bc/` | Mixed-boundary experiment outputs |
| `outputs_mixed_bc - best/` | Selected best mixed-boundary run |
| `outputs_mixed_bc_M1/` | Mixed-boundary ablation M1 |
| `outputs_mixed_bc_M2/` | Mixed-boundary ablation M2 |
| `outputs_mixed_bc_M3/` | Mixed-boundary ablation M3 |
| `outputs_mixed_bc_M3a/` | Mixed-boundary ablation M3a |

Common saved files include:

- `config_snapshot.json`: configuration used for a run
- `*.npy`: generated loads, branch inputs, boundary-condition arrays, reference
  fields, predicted fields, and error fields
- `*.index` and `*.data-00000-of-00001`: TensorFlow checkpoint weights
- `mixed_bc_prediction_val.csv`: validation prediction summary
- `*.png` and `*.pdf`: generated figures

## Reproducing Paper Results

To reproduce a result from a saved run:

1. Install dependencies with `pip install -r requirements.txt`.
2. Check the corresponding `config_snapshot.json` in the output directory.
3. Use the matching evaluation script in `experiments/`.
4. Compare the generated CSV/figures with the saved files in the relevant
   `outputs*` directory.

For example, to evaluate the M3a mixed-boundary experiment:

```bash
python -m experiments.evaluate_mixed_bc_prediction_M3a
```

## Data and Model Release Notes

This repository is about 160 MB and contains saved arrays, figures, and
TensorFlow weights. It is small enough for a normal GitHub repository, but for a
formal paper artifact you may also consider:

- keeping code and selected small results in GitHub
- uploading complete trained weights and full result arrays to Zenodo, Figshare,
  or a GitHub Release
- adding the external archive DOI/link here after publication

If only code is meant to be hosted on GitHub, move large or repeated
experimental outputs out of the repository and keep only representative results.

## Citation

If you use this code or data, please cite:

```bibtex
@article{replace_with_final_citation,
  title   = {Replace with the final paper title},
  author  = {Replace with author list},
  journal = {Replace with journal or preprint server},
  year    = {2026}
}
```

## License

This repository is released under the MIT License. See `LICENSE` for details.

If the saved data arrays, trained weights, and figures need a different license
for journal or institutional requirements, please state that explicitly in this
section before public release.

## Notes Before Public Upload

Before uploading this repository as a public paper artifact, it is recommended
to:

- check and fix garbled Chinese comments in the source files
- confirm which `outputs*` directories should be included
- remove Python cache files and temporary local files
- record exact software and hardware versions for the final paper results
- update this README with the final paper title, authors, citation, and DOI
