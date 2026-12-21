"""
R7 — Statistical Analysis of Frozen Independent-Test Results
==============================================================

Purpose:
    Compute confidence intervals for independent-test accuracy and
    report aggregate performance metrics for MaizeLeafNet and the
    R5 benchmark models.

Protocol:
    - Independent test set is post-training only.
    - No training.
    - No tuning.
    - No checkpoint selection.
    - Accuracy confidence intervals are computed from the observed
      correct/total counts.
    - Bootstrap CIs are calculated only when individual predictions
      are available.
    - Missing bootstrap prediction vectors are reported as REVIEW,
      not as a procedural failure.

Authoritative MaizeLeafNet artifact:
    independent_test/seed_42_auc/independent_test_results_auc.json
"""

from pathlib import Path
import json
import hashlib
import math
from statistics import NormalDist


# ============================================================================
# CONFIGURATION
# ============================================================================

# This file is <repository>/revision_2026/07_statistics/code/.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

TEST_DIR = PROJECT_ROOT / "dataset" / "test"

# AUTHORITATIVE MAIZELEAFNET R7 SOURCE
MAIZELEAFNET_ARTIFACT = (
    PROJECT_ROOT
    / "independent_test"
    / "seed_42_auc"
    / "independent_test_results_auc.json"
)

BENCHMARK_ROOT = (
    PROJECT_ROOT
    / "revision_2026"
    / "05_benchmarks"
    / "results"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "revision_2026"
    / "07_statistics"
    / "results"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = RESULTS_DIR / "r7_statistical_analysis_v2.json"
OUTPUT_TXT = RESULTS_DIR / "r7_statistical_analysis_v2.txt"

EXPECTED_TOTAL = 630

CLASS_NAMES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot",
]

EXPECTED_CLASS_COUNTS = {
    "Blight": 172,
    "Healthy": 175,
    "Rust": 196,
    "Spot": 87,
}

CONFIDENCE_LEVEL = 0.95
ALPHA = 1.0 - CONFIDENCE_LEVEL

# Benchmark artifacts from the already-audited R5 results.
BENCHMARKS = {
    "EfficientNet-B0": (
        BENCHMARK_ROOT
        / "efficientnet_b0"
        / "independent_test_summary.json"
    ),
    "MobileNetV3-Small": (
        BENCHMARK_ROOT
        / "mobilenetv3_small"
        / "test_summary.json"
    ),
    "ShuffleNetV2 1.0x": (
        BENCHMARK_ROOT
        / "shufflenetv2"
        / "independent_test_results.json"
    ),
    "SqueezeNet 1.1": (
        BENCHMARK_ROOT
        / "squeezenet"
        / "independent_test_results.json"
    ),
}


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_images(directory):
    counts = {}

    for class_name in CLASS_NAMES:
        class_dir = directory / class_name

        if not class_dir.exists():
            counts[class_name] = 0
            continue

        count = sum(
            1
            for p in class_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp",
            }
        )

        counts[class_name] = count

    return counts


def wilson_interval(correct, total, confidence=0.95):
    if total <= 0:
        return None, None

    z = NormalDist().inv_cdf(
        1.0 - (1.0 - confidence) / 2.0
    )

    p = correct / total

    denominator = 1.0 + (z * z / total)

    center = (
        p
        + (z * z / (2.0 * total))
    ) / denominator

    margin = (
        z
        * math.sqrt(
            (
                p * (1.0 - p) / total
            )
            + (z * z / (4.0 * total * total))
        )
        / denominator
    )

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)

    return lower, upper


def exact_binomial_interval(correct, total, confidence=0.95):
    """
    Exact Clopper-Pearson interval.

    Uses scipy.stats when available. If scipy is unavailable,
    returns None rather than substituting an approximate interval.
    """

    try:
        from scipy.stats import beta
    except ImportError:
        return None, None

    alpha = 1.0 - confidence

    if correct == 0:
        lower = 0.0
    else:
        lower = beta.ppf(
            alpha / 2.0,
            correct,
            total - correct + 1,
        )

    if correct == total:
        upper = 1.0
    else:
        upper = beta.ppf(
            1.0 - alpha / 2.0,
            correct + 1,
            total - correct,
        )

    return lower, upper


def find_value(data, keys):
    """
    Search recursively for the first matching key.
    """

    if isinstance(data, dict):

        for key in keys:
            if key in data:
                return data[key]

        for value in data.values():
            result = find_value(value, keys)

            if result is not None:
                return result

    elif isinstance(data, list):

        for item in data:
            result = find_value(item, keys)

            if result is not None:
                return result

    return None


def find_predictions(data):
    """
    Attempt to locate individual prediction vectors.

    We deliberately do not calculate bootstrap CIs unless actual
    per-image prediction information is present.
    """

    candidate_keys = [
        "predictions",
        "individual_predictions",
        "y_pred",
        "predicted_labels",
        "prediction_labels",
    ]

    result = find_value(data, candidate_keys)

    if isinstance(result, list):
        return result

    return None


def extract_accuracy_info(data):
    """
    Extract accuracy and sample count from an artifact.
    """

    accuracy = find_value(
        data,
        [
            "accuracy",
            "test_accuracy",
            "accuracy_percent",
            "test_accuracy_percent",
        ],
    )

    total = find_value(
        data,
        [
            "test_images_evaluated",
            "test_samples",
            "test_images",
            "independent_test_images",
            "total",
            "support",
        ],
    )

    correct = find_value(
        data,
        [
            "correct",
            "correct_predictions",
            "num_correct",
        ],
    )

    # If total is not available, use the authoritative independent
    # test size for this project.
    if total is None:
        total = EXPECTED_TOTAL

    try:
        total = int(total)
    except (TypeError, ValueError):
        total = EXPECTED_TOTAL

    # Accuracy may be expressed as a fraction or percentage.
    if accuracy is not None:

        try:
            accuracy_float = float(accuracy)
        except (TypeError, ValueError):
            accuracy_float = None

    else:
        accuracy_float = None

    if accuracy_float is not None:

        if accuracy_float > 1.0:
            accuracy_fraction = accuracy_float / 100.0
        else:
            accuracy_fraction = accuracy_float

    else:
        accuracy_fraction = None

    if correct is None and accuracy_fraction is not None:
        correct = round(
            accuracy_fraction * total
        )

    if correct is not None:
        try:
            correct = int(correct)
        except (TypeError, ValueError):
            correct = None

    if correct is None or total <= 0:
        return None, None, None

    accuracy_fraction = correct / total

    return accuracy_fraction, correct, total


def extract_metrics(data):
    return {
        "macro_precision": find_value(
            data,
            ["macro_precision"],
        ),
        "macro_recall": find_value(
            data,
            ["macro_recall"],
        ),
        "macro_f1": find_value(
            data,
            ["macro_f1", "macro_f1_score"],
        ),
        "macro_roc_auc": find_value(
            data,
            ["macro_roc_auc"],
        ),
        "weighted_roc_auc": find_value(
            data,
            ["weighted_roc_auc"],
        ),
    }


def format_percent(value):
    if value is None:
        return "NOT AVAILABLE"

    return f"{value * 100.0:.4f}%"


def format_metric(value):
    if value is None:
        return "NOT FOUND"

    return f"{float(value):.6f}"


# ============================================================================
# DATASET AUDIT
# ============================================================================

dataset_counts = count_images(TEST_DIR)
dataset_total = sum(dataset_counts.values())

dataset_pass = (
    dataset_total == EXPECTED_TOTAL
    and dataset_counts == EXPECTED_CLASS_COUNTS
)


# ============================================================================
# REPORT STRUCTURES
# ============================================================================

report = {
    "experiment": "R7_statistical_analysis_v2",
    "confidence_level": CONFIDENCE_LEVEL,
    "independent_test_set": {
        "directory": str(TEST_DIR),
        "expected_total": EXPECTED_TOTAL,
        "observed_total": dataset_total,
        "class_counts": dataset_counts,
        "audit_pass": dataset_pass,
    },
    "models": {},
    "protocol": {
        "training": False,
        "tuning": False,
        "checkpoint_selection": False,
        "post_hoc_analysis_only": True,
    },
}


# ============================================================================
# HEADER
# ============================================================================

lines = []

lines.append("=" * 80)
lines.append(
    "R7 — STATISTICAL ANALYSIS OF FROZEN INDEPENDENT-TEST RESULTS v2"
)
lines.append("=" * 80)
lines.append(f"Project root:               {PROJECT_ROOT}")
lines.append(f"Independent test directory: {TEST_DIR}")
lines.append(f"R7 results directory:       {RESULTS_DIR}")
lines.append(f"Confidence level:           {CONFIDENCE_LEVEL * 100:.1f}%")
lines.append("")


# ============================================================================
# INDEPENDENT TEST SET AUDIT
# ============================================================================

lines.append("=" * 80)
lines.append("INDEPENDENT TEST SET AUDIT")
lines.append("=" * 80)

lines.append(
    f"Test directory exists:       "
    f"{'PASS' if TEST_DIR.exists() else 'FAIL'}"
)

for class_name in CLASS_NAMES:
    observed = dataset_counts[class_name]
    expected = EXPECTED_CLASS_COUNTS[class_name]

    status = "PASS" if observed == expected else "FAIL"

    lines.append(
        f"{class_name:<12}: {observed:>3} / {expected:<3}  {status}"
    )

lines.append("-" * 80)
lines.append(
    f"Total independent-test images: {dataset_total}"
)

lines.append(
    "Expected 630-image independent test set: "
    + ("PASS" if dataset_pass else "FAIL")
)

lines.append("")


# ============================================================================
# MAIZELEAFNET
# ============================================================================

lines.append("=" * 80)
lines.append("R7 STATISTICAL ANALYSIS — MaizeLeafNet")
lines.append("=" * 80)

maize_result = {
    "artifact": str(MAIZELEAFNET_ARTIFACT),
    "artifact_exists": MAIZELEAFNET_ARTIFACT.exists(),
}

if MAIZELEAFNET_ARTIFACT.exists():

    artifact_sha = sha256_file(MAIZELEAFNET_ARTIFACT)
    data = load_json(MAIZELEAFNET_ARTIFACT)

    maize_result["artifact_sha256"] = artifact_sha

    accuracy, correct, total = extract_accuracy_info(data)

    metrics = extract_metrics(data)

    predictions = find_predictions(data)

    wilson_low, wilson_high = wilson_interval(
        correct,
        total,
        CONFIDENCE_LEVEL,
    )

    exact_low, exact_high = exact_binomial_interval(
        correct,
        total,
        CONFIDENCE_LEVEL,
    )

    maize_result.update(
        {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "wilson_95_ci": {
                "lower": wilson_low,
                "upper": wilson_high,
            },
            "exact_binomial_95_ci": {
                "lower": exact_low,
                "upper": exact_high,
            },
            "metrics": metrics,
            "individual_predictions_available": (
                predictions is not None
            ),
            "bootstrap_ci_calculated": False,
        }
    )

    artifact_valid = (
        total == EXPECTED_TOTAL
        and correct is not None
        and accuracy is not None
    )

    lines.append("")
    lines.append(
        "Artifact found:             PASS"
    )
    lines.append(
        f"Artifact:                    {MAIZELEAFNET_ARTIFACT}"
    )
    lines.append(
        f"Artifact SHA-256:            {artifact_sha}"
    )

    lines.append("")
    lines.append("ACCURACY")
    lines.append("-" * 80)
    lines.append(
        f"Accuracy:                    {format_percent(accuracy)}"
    )
    lines.append(
        f"Correct / total:             {correct} / {total}"
    )

    if wilson_low is not None:
        lines.append(
            f"Wilson 95% CI:              "
            f"{format_percent(wilson_low)} – "
            f"{format_percent(wilson_high)}"
        )
    else:
        lines.append(
            "Wilson 95% CI:              NOT AVAILABLE"
        )

    if exact_low is not None:
        lines.append(
            f"Exact binomial 95% CI:      "
            f"{format_percent(exact_low)} – "
            f"{format_percent(exact_high)}"
        )
    else:
        lines.append(
            "Exact binomial 95% CI:      NOT AVAILABLE"
        )

    lines.append("")
    lines.append("AGGREGATE METRICS")
    lines.append("-" * 80)

    for key, value in metrics.items():
        lines.append(
            f"{key:<28}: {format_metric(value)}"
        )

    lines.append("")
    lines.append("BOOTSTRAP AVAILABILITY")
    lines.append("-" * 80)

    if predictions is not None:
        lines.append(
            "Individual predictions available: YES"
        )
        lines.append(
            "Bootstrap CIs:                 NOT CALCULATED "
            "(R7 v2 does not alter the frozen evidence)"
        )
    else:
        lines.append(
            "Individual predictions available: NO"
        )
        lines.append(
            "Bootstrap CIs:                 NOT CALCULATED"
        )

    lines.append("")
    lines.append("NOTES")
    lines.append("-" * 80)
    lines.append(
        "- Accuracy confidence intervals were calculated from the "
        "observed independent-test correct/total count."
    )

    if predictions is None:
        lines.append(
            "- Individual prediction vectors were not present; "
            "bootstrap CIs for macro metrics were not calculated."
        )

else:

    artifact_valid = False

    lines.append("")
    lines.append(
        "Artifact found:             FAIL"
    )
    lines.append(
        f"Expected artifact:           {MAIZELEAFNET_ARTIFACT}"
    )

    maize_result["error"] = (
        "Authoritative MaizeLeafNet independent-test artifact not found."
    )

    lines.append("")
    lines.append("R7 cannot calculate MaizeLeafNet statistics.")
    lines.append(
        "Verify the authoritative independent_test_results_auc.json path."
    )


maize_result["artifact_valid"] = artifact_valid

report["models"]["MaizeLeafNet"] = maize_result

lines.append("")


# ============================================================================
# R5 BENCHMARK MODELS
# ============================================================================

for model_name, artifact_path in BENCHMARKS.items():

    lines.append("=" * 80)
    lines.append(
        f"R7 STATISTICAL ANALYSIS — {model_name}"
    )
    lines.append("=" * 80)

    result = {
        "artifact": str(artifact_path),
        "artifact_exists": artifact_path.exists(),
    }

    if not artifact_path.exists():

        lines.append("")
        lines.append(
            "Artifact found:             FAIL"
        )
        lines.append(
            f"Artifact:                    {artifact_path}"
        )

        result["artifact_valid"] = False
        result["error"] = "Artifact not found."

        report["models"][model_name] = result

        lines.append("")
        continue

    data = load_json(artifact_path)

    artifact_sha = sha256_file(artifact_path)

    accuracy, correct, total = extract_accuracy_info(data)

    metrics = extract_metrics(data)

    wilson_low, wilson_high = wilson_interval(
        correct,
        total,
        CONFIDENCE_LEVEL,
    )

    exact_low, exact_high = exact_binomial_interval(
        correct,
        total,
        CONFIDENCE_LEVEL,
    )

    result.update(
        {
            "artifact_sha256": artifact_sha,
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "wilson_95_ci": {
                "lower": wilson_low,
                "upper": wilson_high,
            },
            "exact_binomial_95_ci": {
                "lower": exact_low,
                "upper": exact_high,
            },
            "metrics": metrics,
            "individual_predictions_available": (
                find_predictions(data) is not None
            ),
            "bootstrap_ci_calculated": False,
        }
    )

    artifact_valid = (
        total == EXPECTED_TOTAL
        and correct is not None
        and accuracy is not None
    )

    result["artifact_valid"] = artifact_valid

    lines.append("")
    lines.append(
        "Artifact found:             PASS"
    )
    lines.append(
        f"Artifact:                    {artifact_path}"
    )
    lines.append(
        f"Artifact SHA-256:            {artifact_sha}"
    )

    lines.append("")
    lines.append("ACCURACY")
    lines.append("-" * 80)
    lines.append(
        f"Accuracy:                    {format_percent(accuracy)}"
    )
    lines.append(
        f"Correct / total:             {correct} / {total}"
    )

    lines.append(
        f"Wilson 95% CI:              "
        f"{format_percent(wilson_low)} – "
        f"{format_percent(wilson_high)}"
    )

    if exact_low is not None:
        lines.append(
            f"Exact binomial 95% CI:      "
            f"{format_percent(exact_low)} – "
            f"{format_percent(exact_high)}"
        )
    else:
        lines.append(
            "Exact binomial 95% CI:      NOT AVAILABLE"
        )

    lines.append("")
    lines.append("AGGREGATE METRICS")
    lines.append("-" * 80)

    for key, value in metrics.items():
        lines.append(
            f"{key:<28}: {format_metric(value)}"
        )

    lines.append("")
    lines.append("BOOTSTRAP AVAILABILITY")
    lines.append("-" * 80)
    lines.append(
        "Individual predictions available: "
        + (
            "YES"
            if result["individual_predictions_available"]
            else "NO"
        )
    )
    lines.append(
        "Bootstrap CIs:                 NOT CALCULATED"
    )

    report["models"][model_name] = result

    lines.append("")


# ============================================================================
# CROSS-MODEL SUMMARY
# ============================================================================

lines.append("=" * 80)
lines.append("R7 CROSS-MODEL SUMMARY")
lines.append("=" * 80)

lines.append("")
lines.append(
    f"{'Model':<25}"
    f"{'Accuracy':>12}"
    f"{'Wilson 95% CI':>27}"
)
lines.append("-" * 68)

for model_name, result in report["models"].items():

    accuracy = result.get("accuracy")

    ci = result.get("wilson_95_ci", {})

    lower = ci.get("lower")
    upper = ci.get("upper")

    if accuracy is None:
        accuracy_text = "N/A"
    else:
        accuracy_text = f"{accuracy * 100:.4f}%"

    if lower is None or upper is None:
        ci_text = "N/A"
    else:
        ci_text = (
            f"{lower * 100:.4f}% – "
            f"{upper * 100:.4f}%"
        )

    lines.append(
        f"{model_name:<25}"
        f"{accuracy_text:>12}"
        f"{ci_text:>27}"
    )


# ============================================================================
# PROTOCOL
# ============================================================================

lines.append("")
lines.append("=" * 80)
lines.append("R7 PROTOCOL")
lines.append("=" * 80)

lines.append("No training")
lines.append("No tuning")
lines.append("No checkpoint selection")
lines.append("Post-hoc statistical analysis only")
lines.append(
    "Accuracy confidence intervals computed from frozen "
    "independent-test outcomes."
)
lines.append(
    "Bootstrap CIs are not calculated without individual "
    "prediction records."
)


# ============================================================================
# FINAL STATUS
# ============================================================================

maize_ok = (
    report["models"]["MaizeLeafNet"].get("artifact_valid", False)
)

benchmark_failures = []

for model_name in BENCHMARKS:

    if not report["models"][model_name].get(
        "artifact_valid",
        False,
    ):
        benchmark_failures.append(model_name)


if dataset_pass and maize_ok and not benchmark_failures:
    overall_status = "PASS"
else:
    overall_status = "REVIEW"


report["overall_status"] = overall_status

lines.append("")
lines.append("=" * 80)
lines.append("R7 STATISTICAL ANALYSIS COMPLETE")
lines.append("=" * 80)
lines.append(
    f"Overall R7 status: {overall_status}"
)
lines.append("")
lines.append(
    "Important:"
)
lines.append(
    "This analysis is post-hoc and uses frozen independent-test results."
)
lines.append(
    "It does not establish biological superiority or causal performance."
)
lines.append(
    "Confidence intervals describe statistical uncertainty around "
    "the observed accuracy."
)
lines.append(
    "Bootstrap CIs are not inferred when individual prediction vectors "
    "are unavailable."
)
lines.append("")


# ============================================================================
# SAVE OUTPUTS
# ============================================================================

with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        report,
        f,
        indent=4,
    )


with open(
    OUTPUT_TXT,
    "w",
    encoding="utf-8",
) as f:
    f.write("\n".join(lines))


# ============================================================================
# CONSOLE OUTPUT
# ============================================================================

print("\n".join(lines))

print("=" * 80)
print("R7 OUTPUT FILES")
print("=" * 80)
print(f"JSON results:")
print(OUTPUT_JSON)
print("")
print("Human-readable report:")
print(OUTPUT_TXT)
print("")
print("Process completed.")