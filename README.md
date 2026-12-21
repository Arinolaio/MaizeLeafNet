# MaizeLeafNet: code for the manuscript and revision analyses

This repository contains a curated subset of the research code supplied for the MaizeLeafNet study. It preserves the original relative paths for the principal training and revision scripts wherever possible. It is a source-code release, not a complete executable reproduction package: the dataset, trained checkpoints, result files, and some environment-specific assets are intentionally not included.

## Study overview

MaizeLeafNet is a compact four-class CNN trained from scratch for plant-leaf disease classification (Blight, Healthy, Rust, Spot). The benchmark CNNs are initialized with pretrained torchvision weights and fine-tuned. The benchmark scripts document their weight-enum configuration. Do not describe all models as trained from scratch.

## Repository layout

- `models/`: MaizeLeafNet and ReLU-ablation model definitions.
- `train4v2_rerun_2026_08.py`: seed-42 MaizeLeafNet training implementation. It uses `dataset/train` and `dataset/val`; it does not load `dataset/test` during training.
- `final_independent_test.py`: seed-42 frozen-checkpoint independent-test evaluation with ROC/AUC analysis.
- `revision_2026/03_architecture_ablation/`: ReLU ablation.
- `revision_2026/04_multiseed/`: multi-seed training and independent-test evaluation/probability generation.
- `revision_2026/05_benchmarks/`: four pretrained benchmark training and evaluation scripts.
- `revision_2026/02_baseline_profiling/`: baseline profiling.
- `revision_2026/06_gradcam/`: Grad-CAM generation and audit.
- `revision_2026/07_statistics/`: statistical analysis and v4 audit.
- `revision_2026/01_perceptual_duplicate_audit/`: perceptual duplicate screening.
- `audit_model_macs_flops.py`: architecture-level MAC/FLOP calculation.

## Data arrangement

The scripts expect a project-level `dataset/` directory with this ImageFolder layout:

```text
dataset/
  train/
    Blight/
    Healthy/
    Rust/
    Spot/
  val/
    Blight/
    Healthy/
    Rust/
    Spot/
  test/
    Blight/
    Healthy/
    Rust/
    Spot/
```

The dataset is not included. Obtain it from the authors or the source permitted for your study, and verify the class mapping and split manifests before use. Do not redistribute images without the relevant rights.

## Environment

The author's environment inventory, recorded on 21 December 2026, reports Python 3.11.8 on Windows with CPU-only PyTorch:

| Component | Recorded version |
|---|---:|
| Python | 3.11.8 |
| PyTorch | 2.11.0+cpu |
| torchvision | 0.26.0+cpu |
| NumPy | 2.4.4 |
| scikit-learn | 1.8.0 |
| SciPy | 1.17.1 |
| pandas | 3.0.2 |
| Pillow | 12.2.0 |
| Matplotlib | 3.10.9 |
| ImageHash | 4.3.2 |
| CUDA available | No |

These versions were verified in the author's current Python environment on the date above. They should not be interpreted as proof that every version was present during the original historical experiment runs. `requirements.txt` records this audited environment for a practical starting point; it is not a complete cross-platform lockfile. The PyTorch pins target CPU wheels. For GPU use, install the matching PyTorch/torchvision builds for the target CUDA platform and revise the environment record accordingly.

From a fresh Python 3.11 environment, install the requirements with:

```bash
python -m pip install -r requirements.txt
```

The CPU wheel index is specified in `requirements.txt`. Package availability can vary by platform and release index; if pip cannot resolve a pinned wheel, consult the official PyTorch installation selector and install a mutually compatible PyTorch/torchvision pair before installing the remaining packages.

## Running the principal experiment

1. Place the dataset in the layout above.
2. Keep `models/plant_cnnv2.py` and `train4v2_rerun_2026_08.py` in the repository root structure shown here.
3. Run the training script from the repository root. It creates `experiments/train4v2_rerun_2026_08/` and writes checkpoints and training outputs there.
4. For independent testing, use `final_independent_test.py` only after placing the frozen seed-42 checkpoint at the path expected by that script. Confirm the checkpoint identity before evaluating.

**Important:** `final_independent_test.py` is the seed-42 evaluation script whose embedded checks expect checkpoint epoch 35 and validation accuracy approximately 91.26%. The separate `evaluate_rerun_independent_test.py` candidate was deliberately not included: its hard-coded checks expect epoch 36 and validation accuracy 90.79365079%, which conflict with the authoritative seed-42 provenance recorded for this manuscript.

## Benchmark experiments

The four benchmark training scripts are in `revision_2026/05_benchmarks/code/`. They use pretrained torchvision weight enums and replace the classification heads for four classes. Their exact data paths and output paths are defined in each script and may need adjustment for a different machine. Inspect the scripts before running: training will create checkpoints and can take substantial time.

## Results traceability

See `RESULTS_TO_MANUSCRIPT.md` for the experiment-to-script mapping and a list of evidence artifacts that are not included in this source-only archive.

## Reproducibility and scientific-use notes

- The repository contains scripts, not the original dataset, checkpoints, logs, or complete result artifacts. Consequently, a fresh user cannot reproduce the numerical tables from this repository alone.
- The curated scripts use repository-relative paths derived from `Path(__file__)` where applicable. Dataset, checkpoint, and result artifacts must be placed in the documented relative locations; inspect each script for its specific expected inputs before execution.
- Some audit scripts are read-only; others create output files. Read each script's header and configuration before running it.
- The seed-42 test evaluation must use the frozen checkpoint and must not be used for model selection or tuning.
- The single-run SiLU/ReLU comparison is an ablation result, not a multi-run statistical conclusion.
- The reported benchmark results should be interpreted as pretrained/fine-tuned comparisons against a scratch-trained MaizeLeafNet, not a controlled comparison of training strategies.
- FLOPs/MACs are implementation-specific estimates; consult the calculation script for included operators and assumptions.

## Citation

Please cite the associated MaizeLeafNet manuscript once its final bibliographic details are available. A citation entry and DOI will be added here after publication.

## License

The original MaizeLeafNet source code in this repository is released under the MIT License; see `LICENSE`. This licence applies to the authors' code only. Third-party packages, pretrained model weights, datasets, and any externally sourced assets remain subject to their respective licences and terms. The dataset and trained checkpoints are not included in this repository.
