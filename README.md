## Scalable Utility-Aware Multiclass Calibration

This repository contains the official implementation for the paper

> **[Scalable Utility-Aware Multiclass Calibration](https://arxiv.org/abs/2510.25458)**  
> Mahmoud Hegazy, Michael I. Jordan, Aymeric Dieuleveut

Please cite the paper if you build on this implementation.


### Acknowledgements

Implementations for several standard calibration methods in `calibration_methods/` are adapted from [`calibration-baselines`](https://github.com/tiagosalvador/calibration-baselines) by Tiago Salvador.

### Citation

```
@misc{hegazy2025scalableutilityawaremulticlasscalibration,
      title={Scalable Utility-Aware Multiclass Calibration},
      author={Mahmoud Hegazy and Michael I. Jordan and Aymeric Dieuleveut},
      year={2025},
      eprint={2510.25458},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2510.25458},
}
```

### Prerequisites

- Python 3.x
- PyTorch
- NumPy
- SciPy
- JAX & JAXlib
- Matplotlib (only needed if you add plotting)
- scikit-learn
- scikit-optimize (for optional inner tuning in post-hoc)
- tqdm
- pandas (for result post-processing)

Install commonly used packages:

```bash
pip install torch numpy scipy jax jaxlib matplotlib scikit-learn scikit-optimize tqdm pandas gensim
```

### Directory Structure (code)

```
code/
├── calibration_methods/                 # Standard post-hoc calibration algorithms
├── utility_cal/                         # JAX-based utility calibration package (metrics + helpers)
│   ├── metrics.py
│   ├── post_hoc_calibrator.py
│   ├── util_* (rank, linear, dcg, word2vec, etc.)
│   └── small_attic_rebuttal_stuff_too/ (auxiliary experiments/utilities)
├── evaluate_calibration.py              # Baselines: run standard calibrators and save results
├── run_post_hoc.py                      # Iterative utility calibration (post-hoc patching)
├── run_patching.py                      # Variant entrypoint for iterative patching (with tuning opts)
├── recompute_metrics.py                 # Recompute metrics from saved probs/labels across methods
├── compute_ecdf_data.py                 # Build UC error distributions (linear/rank) for ECDF plots
├── process_results.py                   # Format CSV results for table-ready output
├── uncertainty_measures.py              # ECE/NLL/Brier/accuracy and related utilities
└── README.md                            # This file
```

### Data Preparation

Create a root directory named `logits`, with one subdirectory per model–dataset pair, e.g., `ViT_Base_P16_224_ImageNet1k` or `ResNet50_ImageNet1k`.

Preferred file naming (dataset-inferred):
- `{dataset}_logits.pt` with shape `(n_samples, n_classes)`
- `{dataset}_labels.pt` with shape `(n_samples,)`

Supported alternatives (scripts attempt multiple patterns):
- Any matching pair `*_logits.pt` / `*_labels.pt`
- `logits.pt` / `labels.pt`
- NumPy variants: `{dataset}_logits.npy` / `{dataset}_labels.npy`, any matching `*_logits.npy` + `*_labels.npy`, or `logits.npy` / `labels.npy`

Dataset name is inferred from the model directory name (e.g., contains `CIFAR10`, `CIFAR100`, or `ImageNet`).

### Running Experiments and Reproducing Results

#### 1) Standard Calibration Baselines

Script: `evaluate_calibration.py`

Purpose: Split data into calibration/test across multiple random splits, fit standard calibrators, evaluate uncertainty metrics, and save all split-wise artifacts under `results/`.

Usage:
```bash
python evaluate_calibration.py \
  --model-path ./logits/YourModel_YourDataset \
  --n-splits 5 \
  --val-ratio 0.7 \
  --output calibration_results.csv
```

Key arguments:
- `--model-path`: Directory with logits/labels (PT or NPY; dataset inferred)
- `--n-splits`: Number of random splits (default: 5)
- `--val-ratio`: Fraction of data for calibration/validation (default: 0.7)
- `--fit-batch-size`, `--predict-batch-size`: Batching for certain calibrators
- `--output`: Path to write a running summary CSV (also writes `final_results.csv` in `results/`)

Outputs (per `./logits/YourModel_YourDataset/results/`):
- One subfolder per method (`Uncalibrated`, `VectorScaling`, `MatrixScaling`, `Dirichlet*`, etc.)
- For each split `s` (1-based):
  - `val_probs_s.npy`, `test_probs_s.npy`
  - `val_labels_s.npy`, `test_labels_s.npy`
  - `metrics_s.json`
- Split index files: `split_s_val_indices.npy`, `split_s_test_indices.npy`
- `config.json` and an aggregated `final_results.csv`

#### 2) Post-Hoc Utility Calibration (Iterative Patching)

Script: `run_post_hoc.py` (for post-hoc baselines) or `run_patching.py` (for patching algorithm)


Typical usage:
```bash
python run_post_hoc.py \
  --model-path ./logits/YourModel_YourDataset \
  --n-splits 5 \
  --val-ratio 0.7 \
  --max-iters-cal 200 \
  --n-samples-update-iter 10000 \
  --stepsize-type line_search \
  --utility-types all \
  --verbose
```

Notable arguments:
- `--stepsize-type`: `dynamic_alpha`, `line_search`, or `fixed` (if `fixed`, set `--fixed-stepsize-value`)
- `--utility-types`: any of `cw`, `tk`, `union`, `samp` (sampled rank), `samp_lin` (sampled linear), `all`
- `--tune-first/--no-tune-first` (in `run_patching.py`): optional inner tuning for line-search parameters via Bayesian optimization
- Subsampling and nonmonotone Armijo guard controls are available in `run_patching.py`

Outputs:
- Results are written under `./logits/YourModel_YourDataset/results/{MethodName}/`, where `{MethodName}` encodes settings (utility type, iters, step size, and sampling counts)
- For each split: `test_probs_s.npy`, `test_labels_s.npy`, `metrics_s.json`
- An aggregated summary CSV: `summary_posthoc_uc_{MODEL}_{TIMESTAMP}.csv` in `results/`

#### 3) Recomputing Metrics from Saved Probabilities

Script: `recompute_metrics.py`

Purpose: Recompute metrics (including utility-calibration measures) from `.npy` probabilities and labels saved by other scripts, and summarize across splits.

Usage:
```bash
python recompute_metrics.py \
  --model-dir ./logits/YourModel_YourDataset \
  --output ./logits/YourModel_YourDataset/recomputed_summary.csv \
  --uc-max-samples 1000 \
  --uc-num-subsamples 5
```

Key arguments:
- `--model-dir`: Directory that contains `results/MethodName/test_probs_*.npy` and `test_labels_*.npy`
- `--uc-disable-subsampling`: Disable UC subsampling
- `--uc-max-samples`, `--uc-num-subsamples`, `--uc-seed`: UC computation controls

Output:
- CSV summarizing mean ± std (and max deviation in console) for each metric per method

#### 4) Generating ECDF Data for UC Error Distributions

Script: `compute_ecdf_data.py`

Purpose: Aggregate test predictions across selected splits for each method and compute the distributions of utility calibration errors (linear and rank-based). Saves `.npy` arrays per method and a `_metadata.json`.

Usage:
```bash
python compute_ecdf_data.py \
  --model-dir ./logits/YourModel_YourDataset \
  --output-log-parent-dir ./experiment_cdf_data \
  --target-split-num 1 \
  --num-utility-samples 500 \
  --uc_utility_sample_chunk_size 50
```

Key arguments:
- `--max-splits` (0 for all) or `--target-split-num` (if set, overrides `--max-splits`)
- UC data subsampling controls: `--uc_data_subsample_trigger_n`, `--uc_data_subsample_batch_n`, `--uc_data_num_subsample_batches`, `--uc_data_subsampling_seed`
- `--uc_utility_sample_chunk_size`: chunk size to manage JAX memory

Outputs (under `./experiment_cdf_data/YourModel_YourDataset/cdf_plot_logs/`):
- `{MethodName}_linear_errors.npy`
- `{MethodName}_rank_errors.npy`
- `_metadata.json`

Note: Plotting scripts are not included in `code/`. If you need plots, use your preferred plotting workflow or adapt the plotting utilities from the legacy folder.

#### 5) Post-processing Results

Script: `process_results.py`

Purpose: Reformat a CSV whose `mean` and `std` columns contain dictionaries of metric values into a table with one column per metric.

Usage:
```bash
python process_results.py path/to/your_input_results.csv -o path/to/your_formatted_output.csv
```

### Core Modules (code)

- `uncertainty_measures.py`: ECE variants (equal-mass, equal-width), Brier, NLL, accuracy, and helper utilities
- `utility_cal/`: JAX-based utility calibration metrics and iterative calibrator
  - Rank- and linear-utility UC distributions; DCG- and word2vec-based UC specializations
  - `post_hoc_calibrator.py`: `IterativeUtilityCalibrator` used by post-hoc scripts

 
### Quickstart

```bash
# 1) Baselines (standard calibrators)
python code/evaluate_calibration.py \
  --model-path ./logits/ViT_Base_P16_224_ImageNet1k \
  --n-splits 5 --val-ratio 0.7

# 2) Post-hoc UC (iterative patching)
python code/run_post_hoc.py \
  --model-path ./logits/ViT_Base_P16_224_ImageNet1k \
  --n-splits 5 --val-ratio 0.7 \
  --max-iters-cal 200 --utility-types all --stepsize-type line_search

# 3) Recompute metrics from saved .npy files
python code/recompute_metrics.py --model-dir ./logits/ViT_Base_P16_224_ImageNet1k

# 4) Produce ECDF data logs for plotting
python code/compute_ecdf_data.py \
  --model-dir ./logits/ViT_Base_P16_224_ImageNet1k \
  --output-log-parent-dir ./experiment_cdf_data \
  --target-split-num 1 --num-utility-samples 500
