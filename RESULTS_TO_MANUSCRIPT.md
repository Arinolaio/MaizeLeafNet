# Results-to-manuscript traceability map

This map identifies the source scripts associated with the manuscript analyses. It is **not a substitute for the original result files, checkpoints, split manifests, or logs**. Those evidence artifacts are not included in this source-only archive. Where an artifact is absent, the result is marked as not independently reproducible from this repository alone.

| Manuscript result / analysis | Source code in this repository | Required input evidence (not bundled) | Status from this archive |
|---|---|---|---|
| MaizeLeafNet architecture | `models/plant_cnnv2.py` | None for source inspection; trained checkpoint needed for inference | Architecture source included |
| Seed-42 training | `train4v2_rerun_2026_08.py` | Dataset split, configuration, training log, checkpoint | Training source included; result not regenerated |
| Seed-42 independent test (reported accuracy 96.9841%; checkpoint epoch 35; validation accuracy about 91.2560%) | `final_independent_test.py` | Authoritative seed-42 checkpoint, independent-test dataset, prediction/result JSON and checkpoint SHA-256 | Evaluator source included; evidence not bundled or rerun |
| ReLU ablation | `models/plant_cnn_relu.py`; `revision_2026/03_architecture_ablation/train_relu_ablation.py` | ReLU and SiLU run logs, checkpoints, validation predictions | Source included; single-run result requires cautious interpretation |
| Multi-seed training and test evaluation | `revision_2026/04_multiseed/train_multiseed.py`; `evaluate_r4_seeds_test.py`; `generate_seed123_test_probabilities.py`; `generate_seed2026_test_probabilities.py` | Per-seed checkpoints, metrics JSON, prediction files, split fingerprint | Sources included; numerical results not regenerated |
| Pretrained benchmark comparisons | Four `train_*.py` scripts and four `evaluate_*_test.py` scripts under `revision_2026/05_benchmarks/code/` | Benchmark checkpoints, logs, result summaries, exact package/weight versions | Sources included; benchmark models use pretrained torchvision weight enums and fine-tuning |
| Benchmark audit | `revision_2026/05_benchmarks/code/audit_r5_benchmarks_v3.py` | Benchmark result summaries and checkpoints as required by script | Source included; input artifacts absent |
| Baseline profiling | `revision_2026/02_baseline_profiling/baseline_profile.py`; `audit_maizeleafnet_baseline_profile.py` | Profiling JSON/logs and hardware/software details | Sources included; measurements not regenerated |
| MACs/FLOPs | `audit_model_macs_flops.py` | Model definitions and input dimensions | Source included; verify reported convention and input size against manuscript |
| Dataset split audit | `audit_dataset_splits.py` | Exact dataset files and split manifests | Source included; dataset absent |
| Perceptual duplicate analysis | `revision_2026/01_perceptual_duplicate_audit/perceptual_duplicate_audit.py`; `inspect_cross_partition_pair.py` | Exact dataset images and audit outputs | Sources included; images/results absent |
| Grad-CAM | `revision_2026/06_gradcam/code/generate_gradcam.py`; `audit_gradcam.py` | Frozen checkpoint, test images, generated maps and audit outputs | Sources included; inputs/outputs absent |
| Statistical analysis | `revision_2026/07_statistics/code/r7_statistical_analysis.py`; `audit_r7_statistics_v4.py` | Seed-level and benchmark prediction/result artifacts | Sources included; inputs/results absent |

## Key interpretation safeguards

- MaizeLeafNet is the scratch-trained model; the four benchmark CNNs are initialized using pretrained torchvision weight enums and fine-tuned in the supplied scripts.
- The benchmark comparison is not a controlled comparison of scratch training against scratch training.
- The single-run SiLU/ReLU comparison should not be presented as a multi-run statistical conclusion.
- Do not claim that MaizeLeafNet is the most accurate or most parameter-efficient model; the reported benchmark results include models with higher accuracy and/or fewer parameters.
- Independent-test results must remain a frozen final evaluation and must not be used for model selection or tuning.
- MACs/FLOPs are implementation-specific estimates. Consult `audit_model_macs_flops.py` for counted operators and assumptions.

## Evidence needed to upgrade this map

For every reported table and figure, preserve the generating script version, input artifact paths, output artifact path, seed, split identity/fingerprint, checkpoint SHA-256, and relevant software versions. Add the actual JSON/CSV/log files or stable archived links where redistribution is permitted. Never infer missing provenance from filenames alone.
