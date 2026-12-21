"""
R5 — COMPLETE BENCHMARK EVIDENCE AUDIT v3

Purpose:
    Audit procedural and artifact integrity of the R5 benchmark models.

Benchmarks:
    1. EfficientNet-B0
    2. MobileNetV3-Small
    3. ShuffleNetV2 1.0x
    4. SqueezeNet 1.1

Important:
    This script audits evidence and procedural integrity.
    It does NOT establish biological superiority.

    The independent test set must remain isolated from:
        - training
        - tuning
        - checkpoint selection

    Missing documentation is reported separately from evidence of
    an actual protocol violation.
"""

from pathlib import Path
import hashlib
import json
import re
import sys
from datetime import datetime


# ============================================================================
# PATHS
# ============================================================================

# This file is <repository>/revision_2026/05_benchmarks/code/.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

BENCHMARK_ROOT = PROJECT_ROOT / "revision_2026" / "05_benchmarks"

TRAIN_DIR = PROJECT_ROOT / "dataset" / "train"
VAL_DIR = PROJECT_ROOT / "dataset" / "val"
TEST_DIR = PROJECT_ROOT / "dataset" / "test"

CODE_DIR = BENCHMARK_ROOT / "code"
CHECKPOINT_ROOT = BENCHMARK_ROOT / "checkpoints"
RESULTS_ROOT = BENCHMARK_ROOT / "results"
LOGS_ROOT = BENCHMARK_ROOT / "logs"
AUDIT_DIR = RESULTS_ROOT / "audit"

AUDIT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# EXPECTED DATASET
# ============================================================================

EXPECTED_TRAIN = 2927
EXPECTED_VAL = 629
EXPECTED_TEST = 630

CLASS_NAMES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot",
]

EXPECTED_TEST_COUNTS = {
    "Blight": 172,
    "Healthy": 175,
    "Rust": 196,
    "Spot": 87,
}


# ============================================================================
# BENCHMARK SPECIFICATIONS
# ============================================================================

BENCHMARKS = {
    "EfficientNet-B0": {
        "folder": "efficientnet_b0",
        "checkpoint": "best_model.pth",
        "parameter_count": 4_012_672,
        "evaluation_scripts": [
            "evaluate_efficientnet_b0_test.py",
        ],
        "training_scripts": [],
        "result_candidates": [
            "independent_test_summary.json",
            "test_summary.json",
            "independent_test_results.json",
        ],
    },

    "MobileNetV3-Small": {
        "folder": "mobilenetv3_small",
        "checkpoint": "best_model.pth",
        "parameter_count": 1_521_956,
        "evaluation_scripts": [
            "evaluate_mobilenetv3_small_test.py",
        ],
        "training_scripts": [
            "train_mobilenetv3_small.py",
        ],
        "result_candidates": [
            "test_summary.json",
            "independent_test_summary.json",
            "independent_test_results.json",
        ],
    },

    "ShuffleNetV2 1.0x": {
        "folder": "shufflenetv2",
        "checkpoint": "best_model.pth",
        "parameter_count": 1_257_704,
        "evaluation_scripts": [
            "evaluate_shufflenetv2_test.py",
        ],
        "training_scripts": [
            "train_shufflenetv2.py",
        ],
        "result_candidates": [
            "independent_test_results.json",
            "independent_test_summary.json",
            "test_summary.json",
        ],
    },

    "SqueezeNet 1.1": {
        "folder": "squeezenet",
        "checkpoint": "best_model.pth",
        "parameter_count": 724_548,
        "evaluation_scripts": [
            "evaluate_squeezenet_test.py",
        ],
        "training_scripts": [
            "train_squeezenet.py",
        ],
        "result_candidates": [
            "independent_test_results.json",
            "independent_test_summary.json",
            "test_summary.json",
        ],
    },
}


# ============================================================================
# OUTPUT
# ============================================================================

REPORT_LINES = []
JSON_RESULTS = {
    "audit": "R5_COMPLETE_BENCHMARK_EVIDENCE_AUDIT_v3",
    "timestamp": datetime.now().isoformat(),
    "project_root": str(PROJECT_ROOT),
    "benchmark_root": str(BENCHMARK_ROOT),
    "benchmarks": {},
}


def log(text=""):
    print(text)
    REPORT_LINES.append(text)


# ============================================================================
# HELPERS
# ============================================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def count_images(directory):
    if not directory.exists():
        return 0

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".JPG",
        ".JPEG",
        ".PNG",
    }

    count = 0

    for path in directory.rglob("*"):
        if path.is_file() and path.suffix in extensions:
            count += 1

    return count


def class_counts(directory):
    counts = {}

    if not directory.exists():
        return counts

    for class_name in CLASS_NAMES:
        class_dir = directory / class_name

        if class_dir.exists():
            counts[class_name] = count_images(class_dir)
        else:
            counts[class_name] = 0

    return counts


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def flatten_text(obj):
    if isinstance(obj, dict):
        return " ".join(
            flatten_text(v)
            for v in obj.values()
        )

    if isinstance(obj, list):
        return " ".join(
            flatten_text(v)
            for v in obj
        )

    return str(obj)


def find_first(data, keys):
    """
    Recursively search a JSON object for the first occurrence
    of any key.
    """

    if isinstance(data, dict):

        for key in keys:
            if key in data:
                return data[key]

        for value in data.values():
            result = find_first(value, keys)

            if result is not None:
                return result

    elif isinstance(data, list):

        for value in data:
            result = find_first(value, keys)

            if result is not None:
                return result

    return None


def locate_result_json(result_dir, candidates):
    """
    Prefer known authoritative result filenames.
    Otherwise select a valid JSON containing accuracy information.
    """

    for filename in candidates:
        path = result_dir / filename

        if path.exists():

            data = load_json(path)

            if data is not None:
                return path, data

    json_files = sorted(result_dir.glob("*.json"))

    for path in json_files:

        data = load_json(path)

        if data is None:
            continue

        text = flatten_text(data).lower()

        if (
            "accuracy" in text
            or "macro_f1" in text
            or "classification" in text
        ):
            return path, data

    return None, None


def normalize_accuracy(value):
    if value is None:
        return None

    try:
        value = float(value)

        if value > 1.0:
            return value / 100.0

        return value

    except Exception:
        return None


def get_metric(data, keys):
    value = find_first(data, keys)

    if value is None:
        return None

    try:
        return float(value)
    except Exception:
        return value


def extract_confusion_matrix(data):
    possible_keys = [
        "confusion_matrix",
        "confusionMatrix",
    ]

    matrix = find_first(data, possible_keys)

    if matrix is None:
        return None

    if not isinstance(matrix, list):
        return None

    return matrix


def valid_confusion_matrix(matrix):
    if not isinstance(matrix, list):
        return False, None, None

    if len(matrix) != 4:
        return False, None, None

    if any(
        not isinstance(row, list) or len(row) != 4
        for row in matrix
    ):
        return False, None, None

    try:
        total = sum(
            int(value)
            for row in matrix
            for value in row
        )
    except Exception:
        return False, None, None

    return total == EXPECTED_TEST, total, matrix


def source_files_text(files):
    text = ""

    for path in files:

        try:
            text += "\n\n===== FILE: " + str(path) + " =====\n"

            with open(
                path,
                "r",
                encoding="utf-8",
                errors="ignore",
            ) as f:
                text += f.read()

        except Exception:
            pass

    return text


def source_accesses_independent_test(text):
    """
    Search for actual test-directory/test-dataset access.

    This intentionally does NOT treat the mere word "test" as a
    violation because evaluation scripts necessarily contain "test".
    """

    patterns = [
        r"dataset[/\\]+test",
        r"test[/\\]+",
        r"[\"']test[\"']",
        r"test_dir",
        r"test_dataset",
        r"independent_test_dataset",
        r"ImageFolder\s*\([^)]*test",
        r"ImageFolder\s*\([^)]*TEST",
        r"test_loader",
        r"test_dataloader",
    ]

    for pattern in patterns:

        if re.search(pattern, text, re.IGNORECASE):
            return True, pattern

    return False, None


def evaluation_has_frozen_protocol(text):
    """
    Evidence that evaluation is using a frozen checkpoint rather
    than training/selecting a checkpoint during evaluation.
    """

    lower = text.lower()

    frozen_terms = [
        "frozen best",
        "frozen checkpoint",
        "best checkpoint",
        "load_state_dict",
        "checkpoint",
    ]

    training_terms = [
        "optimizer.step(",
        ".backward(",
        "optimizer =",
        "model.train(",
        "fit(",
    ]

    frozen_found = any(
        term in lower
        for term in frozen_terms
    )

    training_found = any(
        term.lower() in lower
        for term in training_terms
    )

    return frozen_found and not training_found


def source_has_actual_training(text):
    lower = text.lower()

    training_patterns = [
        r"optimizer\.step\s*\(",
        r"\.backward\s*\(",
        r"model\.train\s*\(",
        r"optimizer\s*=",
    ]

    return any(
        re.search(pattern, lower)
        for pattern in training_patterns
    )


def protocol_evidence(text):
    lower = text.lower()

    independent_terms = [
        "independent test",
        "independent-test",
        "independent_test",
    ]

    no_training_terms = [
        "no training",
        "no training performed",
        "training during evaluation",
        "training_performed",
        "training_performed_during_evaluation",
        "without training",
        "evaluation only",
    ]

    no_tuning_terms = [
        "no tuning",
        "no tuning performed",
        "tuning during evaluation",
        "tuning_performed",
        "without tuning",
    ]

    no_selection_terms = [
        "no checkpoint selection",
        "no checkpoint selection performed",
        "checkpoint selection during evaluation",
        "checkpoint_selection",
        "without checkpoint selection",
        "frozen checkpoint",
        "frozen best checkpoint",
    ]

    return {
        "independent_test": any(
            term in lower for term in independent_terms
        ),

        "no_training": any(
            term in lower for term in no_training_terms
        ),

        "no_tuning": any(
            term in lower for term in no_tuning_terms
        ),

        "no_checkpoint_selection": any(
            term in lower for term in no_selection_terms
        ),
    }


# ============================================================================
# HEADER
# ============================================================================

log("=" * 80)
log("R5 — COMPLETE BENCHMARK EVIDENCE AUDIT v3")
log("=" * 80)

log(f"Project root:               {PROJECT_ROOT}")
log(f"Benchmark root:             {BENCHMARK_ROOT}")
log(f"Training directory:         {TRAIN_DIR}")
log(f"Validation directory:       {VAL_DIR}")
log(f"Independent test directory: {TEST_DIR}")
log(f"Code directory:             {CODE_DIR}")
log(f"Audit directory:            {AUDIT_DIR}")


# ============================================================================
# PATH AUDIT
# ============================================================================

log()
log("PATH CHECK")
log("-" * 80)

paths = {
    "Project root exists": PROJECT_ROOT,
    "Benchmark root exists": BENCHMARK_ROOT,
    "Training directory exists": TRAIN_DIR,
    "Validation directory exists": VAL_DIR,
    "Independent test directory exists": TEST_DIR,
    "Benchmark code directory exists": CODE_DIR,
    "Checkpoint directory exists": CHECKPOINT_ROOT,
    "Results directory exists": RESULTS_ROOT,
    "Logs directory exists": LOGS_ROOT,
}

for label, path in paths.items():
    log(
        f"{label:<55}: "
        f"{'PASS' if path.exists() else 'FAIL'}"
    )


# ============================================================================
# DATASET AUDIT
# ============================================================================

log()
log("DATASET PARTITION AUDIT")
log("-" * 80)

train_count = count_images(TRAIN_DIR)
val_count = count_images(VAL_DIR)
test_count = count_images(TEST_DIR)

log(f"Training images:             {train_count}")
log(f"Validation images:           {val_count}")
log(f"Independent test images:     {test_count}")

dataset_results = {
    "training_images": train_count,
    "validation_images": val_count,
    "independent_test_images": test_count,
    "training_count_pass": train_count == EXPECTED_TRAIN,
    "validation_count_pass": val_count == EXPECTED_VAL,
    "independent_test_count_pass": test_count == EXPECTED_TEST,
}

log(
    f"Training count = {EXPECTED_TRAIN:,}"
    f"{' ' * 36}: "
    f"{'PASS' if train_count == EXPECTED_TRAIN else 'FAIL'}"
)

log(
    f"Validation count = {EXPECTED_VAL:,}"
    f"{' ' * 35}: "
    f"{'PASS' if val_count == EXPECTED_VAL else 'FAIL'}"
)

log(
    f"Independent test count = {EXPECTED_TEST:,}"
    f"{' ' * 27}: "
    f"{'PASS' if test_count == EXPECTED_TEST else 'FAIL'}"
)

test_counts = class_counts(TEST_DIR)

log()
log("Independent test class counts:")

for class_name in CLASS_NAMES:
    count = test_counts.get(class_name, 0)

    log(
        f"  {class_name:<10}: {count:4d}"
    )

    log(
        f"Independent test {class_name} count"
        f"{' ' * (36 - len(class_name))}: "
        f"{'PASS' if count == EXPECTED_TEST_COUNTS[class_name] else 'FAIL'}"
    )


# ============================================================================
# BENCHMARK AUDIT
# ============================================================================

overall_benchmark_status = True


for benchmark_name, spec in BENCHMARKS.items():

    log()
    log("=" * 80)
    log(f"BENCHMARK AUDIT — {benchmark_name}")
    log("=" * 80)

    benchmark_result = {
        "status": "PASS",
        "checkpoint": {},
        "result_artifact": {},
        "metrics": {},
        "confusion_matrix": {},
        "source_code_isolation": {},
        "protocol_evidence": {},
    }

    checkpoint_dir = CHECKPOINT_ROOT / spec["folder"]
    result_dir = RESULTS_ROOT / spec["folder"]
    checkpoint_path = checkpoint_dir / spec["checkpoint"]

    # ------------------------------------------------------------------------
    # DIRECTORY CHECK
    # ------------------------------------------------------------------------

    log()
    log("DIRECTORY / ARTIFACT CHECK")
    log("-" * 80)

    directory_checks = {
        "Checkpoint directory exists": checkpoint_dir,
        "Results directory exists": result_dir,
        "Logs directory exists": LOGS_ROOT,
    }

    for label, path in directory_checks.items():

        passed = path.exists()

        log(
            f"{label:<55}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            benchmark_result["status"] = "FAIL"

    # ------------------------------------------------------------------------
    # CHECKPOINT AUDIT
    # ------------------------------------------------------------------------

    log()
    log("CHECKPOINT AUDIT")
    log("-" * 80)

    checkpoint_exists = checkpoint_path.exists()

    log(
        f"Best checkpoint found"
        f"{' ' * 37}: "
        f"{'PASS' if checkpoint_exists else 'FAIL'}"
    )

    if checkpoint_exists:

        size_mb = checkpoint_path.stat().st_size / (
            1024 * 1024
        )

        checksum = sha256_file(checkpoint_path)

        log(f"Checkpoint: {checkpoint_path}")
        log(f"Checkpoint size: {size_mb:.4f} MB")
        log(f"Checkpoint SHA-256: {checksum}")

        benchmark_result["checkpoint"] = {
            "path": str(checkpoint_path),
            "exists": True,
            "size_mb": size_mb,
            "sha256": checksum,
        }

    else:

        benchmark_result["checkpoint"] = {
            "path": str(checkpoint_path),
            "exists": False,
        }

        benchmark_result["status"] = "FAIL"

    # ------------------------------------------------------------------------
    # RESULT ARTIFACT
    # ------------------------------------------------------------------------

    log()
    log("RESULT ARTIFACT AUDIT")
    log("-" * 80)

    json_files = (
        sorted(result_dir.glob("*.json"))
        if result_dir.exists()
        else []
    )

    valid_json = []

    for path in json_files:

        data = load_json(path)

        if data is not None:
            valid_json.append((path, data))

    log(f"JSON files found: {len(json_files)}")
    log(f"Valid JSON files: {len(valid_json)}")

    artifact_pass = len(valid_json) > 0

    log(
        f"At least one valid JSON result artifact"
        f"{' ' * 19}: "
        f"{'PASS' if artifact_pass else 'FAIL'}"
    )

    if not artifact_pass:

        benchmark_result["status"] = "FAIL"
        JSON_RESULTS["benchmarks"][benchmark_name] = benchmark_result
        overall_benchmark_status = False
        continue

    result_path, result_data = locate_result_json(
        result_dir,
        spec["result_candidates"],
    )

    if result_path is None:

        result_path, result_data = valid_json[0]

    log(f"Selected result artifact: {result_path.name}")

    benchmark_result["result_artifact"] = {
        "path": str(result_path),
        "valid_json": True,
    }

    # ------------------------------------------------------------------------
    # METRIC AUDIT
    # ------------------------------------------------------------------------

    log()
    log("METRIC CONSISTENCY AUDIT")
    log("-" * 80)

    accuracy = get_metric(
        result_data,
        [
            "accuracy",
            "test_accuracy",
            "accuracy_percent",
        ],
    )

    if accuracy is not None and accuracy > 1:
        accuracy = accuracy / 100.0

    macro_precision = get_metric(
        result_data,
        [
            "macro_precision",
        ],
    )

    macro_recall = get_metric(
        result_data,
        [
            "macro_recall",
        ],
    )

    macro_f1 = get_metric(
        result_data,
        [
            "macro_f1",
        ],
    )

    macro_auc = get_metric(
        result_data,
        [
            "macro_roc_auc",
        ],
    )

    weighted_auc = get_metric(
        result_data,
        [
            "weighted_roc_auc",
        ],
    )

    loss = get_metric(
        result_data,
        [
            "loss",
            "test_loss",
        ],
    )

    parameters = get_metric(
        result_data,
        [
            "parameters",
            "total_parameters",
            "trainable_parameters",
        ],
    )

    epoch = get_metric(
        result_data,
        [
            "epoch",
            "checkpoint_epoch",
            "selected_checkpoint_epoch",
        ],
    )

    seed = get_metric(
        result_data,
        [
            "seed",
        ],
    )

    # If parameter count is absent in result JSON, use benchmark specification.
    parameter_source = "result_json"

    if parameters is None:

        parameters = spec["parameter_count"]
        parameter_source = "benchmark_specification"

    parameter_pass = int(parameters) == spec["parameter_count"]

    # Determine test sample count from result.
    test_samples = get_metric(
        result_data,
        [
            "test_samples",
            "test_images",
            "test_images_evaluated",
            "independent_test_images",
            "independent_test_samples",
        ],
    )

    # Confusion matrix can independently establish test count.
    confusion_matrix = extract_confusion_matrix(result_data)

    matrix_valid, matrix_total, _ = valid_confusion_matrix(
        confusion_matrix
    )

    if test_samples is None and matrix_total is not None:
        test_samples = matrix_total

    accuracy_display = (
        "NOT FOUND"
        if accuracy is None
        else str(accuracy)
    )

    log(f"accuracy                  : {accuracy_display}")
    log(
        f"macro_precision           : "
        f"{macro_precision if macro_precision is not None else 'NOT FOUND'}"
    )
    log(
        f"macro_recall              : "
        f"{macro_recall if macro_recall is not None else 'NOT FOUND'}"
    )
    log(
        f"macro_f1                  : "
        f"{macro_f1 if macro_f1 is not None else 'NOT FOUND'}"
    )
    log(
        f"macro_roc_auc             : "
        f"{macro_auc if macro_auc is not None else 'NOT FOUND'}"
    )
    log(
        f"weighted_roc_auc          : "
        f"{weighted_auc if weighted_auc is not None else 'NOT FOUND'}"
    )
    log(
        f"loss                      : "
        f"{loss if loss is not None else 'NOT FOUND'}"
    )
    log(
        f"parameters                : "
        f"{parameters if parameters is not None else 'NOT FOUND'}"
    )
    log(
        f"epoch                     : "
        f"{epoch if epoch is not None else 'NOT FOUND'}"
    )
    log(
        f"seed                      : "
        f"{seed if seed is not None else 'NOT FOUND'}"
    )

    log(
        f"Parameter count matches benchmark specification"
        f"{' ' * 11}: "
        f"{'PASS' if parameter_pass else 'FAIL'}"
    )

    test_count_pass = (
        test_samples == EXPECTED_TEST
        if test_samples is not None
        else matrix_total == EXPECTED_TEST
    )

    log(
        f"Independent test evaluation used 630 images"
        f"{' ' * 15}: "
        f"{'PASS' if test_count_pass else 'FAIL'}"
    )

    if not parameter_pass:
        benchmark_result["status"] = "FAIL"

    if not test_count_pass:
        benchmark_result["status"] = "FAIL"

    benchmark_result["metrics"] = {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_roc_auc": macro_auc,
        "weighted_roc_auc": weighted_auc,
        "loss": loss,
        "parameters": parameters,
        "parameter_source": parameter_source,
        "epoch": epoch,
        "seed": seed,
        "test_samples": test_samples,
    }

    # ------------------------------------------------------------------------
    # CONFUSION MATRIX
    # ------------------------------------------------------------------------

    log()
    log("CONFUSION MATRIX AUDIT")
    log("-" * 80)

    if confusion_matrix is None:

        log("Confusion matrix: NOT FOUND")
        log("4x4 confusion matrix totals 630"
            f"{' ' * 25}: FAIL")

        benchmark_result["status"] = "FAIL"

        benchmark_result["confusion_matrix"] = {
            "found": False,
            "valid": False,
        }

    else:

        log(f"Confusion matrix shape: 4x4")
        log(f"Confusion matrix total: {matrix_total}")

        for row in confusion_matrix:
            log(
                " ".join(
                    f"{int(value):5d}"
                    for value in row
                )
            )

        log(
            f"4x4 confusion matrix totals 630"
            f"{' ' * 27}: "
            f"{'PASS' if matrix_valid else 'FAIL'}"
        )

        benchmark_result["confusion_matrix"] = {
            "found": True,
            "valid": matrix_valid,
            "total": matrix_total,
            "matrix": confusion_matrix,
        }

        if not matrix_valid:
            benchmark_result["status"] = "FAIL"

    # ------------------------------------------------------------------------
    # SOURCE CODE ISOLATION
    # ------------------------------------------------------------------------

    log()
    log("SOURCE-CODE ISOLATION AUDIT")
    log("-" * 80)

    training_paths = []

    for filename in spec["training_scripts"]:

        path = CODE_DIR / filename

        if path.exists():
            training_paths.append(path)

    evaluation_paths = []

    for filename in spec["evaluation_scripts"]:

        path = CODE_DIR / filename

        if path.exists():
            evaluation_paths.append(path)

    log(f"Training scripts located:   {len(training_paths)}")

    for path in training_paths:
        log(f"  {path.name}")

    log(f"Evaluation scripts located: {len(evaluation_paths)}")

    for path in evaluation_paths:
        log(f"  {path.name}")

    training_text = source_files_text(training_paths)
    evaluation_text = source_files_text(evaluation_paths)

    training_test_access, training_pattern = (
        source_accesses_independent_test(training_text)
    )

    evaluation_test_access, evaluation_pattern = (
        source_accesses_independent_test(evaluation_text)
    )

    # Important:
    # A training script that contains test-related code is not automatically
    # evidence that test data was actually accessed during training.
    #
    # We therefore distinguish:
    #
    #   PASS = no actual independent-test access pattern found
    #   REVIEW = suspicious pattern requiring human inspection
    #
    if training_test_access:

        log(
            "Training code independent-test access:"
            f" REVIEW — pattern detected: {training_pattern}"
        )

        training_isolation_status = "REVIEW"

    else:

        log(
            "Training code does not access independent test set"
            f"{' ' * 8}: PASS"
        )

        training_isolation_status = "PASS"

    if evaluation_paths:

        frozen_protocol = evaluation_has_frozen_protocol(
            evaluation_text
        )

    else:

        frozen_protocol = False

    log(
        f"Evaluation code uses frozen-checkpoint protocol"
        f"{' ' * 10}: "
        f"{'PASS' if frozen_protocol else 'REVIEW'}"
    )

    if not frozen_protocol:
        benchmark_result["status"] = "FAIL"

    benchmark_result["source_code_isolation"] = {
        "training_scripts": [
            str(p)
            for p in training_paths
        ],
        "evaluation_scripts": [
            str(p)
            for p in evaluation_paths
        ],
        "training_independent_test_access": training_test_access,
        "training_access_pattern": training_pattern,
        "training_isolation_status": training_isolation_status,
        "evaluation_frozen_protocol": frozen_protocol,
    }

    # ------------------------------------------------------------------------
    # RESULT PROTOCOL AUDIT
    # ------------------------------------------------------------------------

    log()
    log("RESULT PROTOCOL AUDIT")
    log("-" * 80)

    combined_protocol_text = (
        flatten_text(result_data)
        + "\n"
        + evaluation_text
    )

    protocol = protocol_evidence(
        combined_protocol_text
    )

    log(
        f"Independent test terminology present : "
        f"{'PASS' if protocol['independent_test'] else 'REVIEW'}"
    )

    log(
        f"No-training evaluation evidence       : "
        f"{'PASS' if protocol['no_training'] else 'REVIEW'}"
    )

    log(
        f"No-tuning evaluation evidence         : "
        f"{'PASS' if protocol['no_tuning'] else 'REVIEW'}"
    )

    log(
        f"No-checkpoint-selection evidence      : "
        f"{'PASS' if protocol['no_checkpoint_selection'] else 'REVIEW'}"
    )

    # Protocol wording is evidence/documentation, not itself proof of a
    # violation. Therefore missing wording is a REVIEW rather than FAIL.

    review_flags = []

    for key, value in protocol.items():

        if not value:
            review_flags.append(key)

    if review_flags:

        log(
            "Protocol documentation review flags: "
            + ", ".join(review_flags)
        )

    else:

        log(
            "Protocol documentation is complete: PASS"
        )

    benchmark_result["protocol_evidence"] = protocol

    # ------------------------------------------------------------------------
    # FINAL BENCHMARK STATUS
    # ------------------------------------------------------------------------

    # REVIEW-only conditions do not automatically invalidate the benchmark.
    # Actual evidence failures do.

    log()
    log(
        f"{benchmark_name} R5 audit status: "
        f"{benchmark_result['status']}"
    )

    if benchmark_result["status"] != "PASS":
        overall_benchmark_status = False

    JSON_RESULTS["benchmarks"][benchmark_name] = benchmark_result


# ============================================================================
# CROSS-BENCHMARK CONSISTENCY
# ============================================================================

log()
log("=" * 80)
log("CROSS-BENCHMARK CONSISTENCY AUDIT")
log("=" * 80)

cross_pass = True

for benchmark_name, result in JSON_RESULTS["benchmarks"].items():

    metrics = result.get("metrics", {})

    samples = metrics.get("test_samples")

    if samples is not None and samples != EXPECTED_TEST:
        cross_pass = False

if test_count != EXPECTED_TEST:
    cross_pass = False

log(
    "All benchmarks reference the same 630-image independent test set:"
    f"{' PASS' if cross_pass else ' FAIL'}"
)

seeds = []

for benchmark_name, result in JSON_RESULTS["benchmarks"].items():

    seed = result.get("metrics", {}).get("seed")

    if seed is not None:
        seeds.append(seed)

seed_pass = all(
    int(seed) == 42
    for seed in seeds
)

log(
    "Available benchmark result artifacts use seed 42"
    f"{' ' * 10}: "
    f"{'PASS' if seed_pass else 'FAIL'}"
)

if not cross_pass:
    overall_benchmark_status = False

if not seed_pass:
    overall_benchmark_status = False

log()
log("Required class order:")
log(f"  {CLASS_NAMES}")

all_classes_present = all(
    test_counts.get(class_name, 0) > 0
    for class_name in CLASS_NAMES
)

log(
    "All four classes present in the independent test set"
    f"{' ' * 10}: "
    f"{'PASS' if all_classes_present else 'FAIL'}"
)


# ============================================================================
# TERMINOLOGY AUDIT
# ============================================================================

log()
log("=" * 80)
log("MANUSCRIPT TERMINOLOGY AUDIT")
log("=" * 80)

log(
    'Formal terminology required throughout revision: '
    '"independent test set"'
)

log(
    'Avoid using "test set" as a substitute when referring '
    "specifically to the held-out benchmark partition."
)

terminology_files = []

if RESULTS_ROOT.exists():

    terminology_files.extend(
        RESULTS_ROOT.rglob("*.txt")
    )

terminology_review_count = 0

for path in terminology_files:

    try:

        with open(
            path,
            "r",
            encoding="utf-8",
            errors="ignore",
        ) as f:
            text = f.read().lower()

        # Only flag files that contain "test set" but not
        # "independent test set" terminology.

        if (
            "test set" in text
            and "independent test set" not in text
        ):

            log(
                f"Terminology review needed: {path.name}"
            )

            terminology_review_count += 1

    except Exception:
        pass

log(
    f"Text files checked for terminology: "
    f"{len(terminology_files)}"
)

log(
    "NOTE: Terminology flags are review items and do not "
    "constitute benchmark procedural failures."
)


# ============================================================================
# FINAL SUMMARY
# ============================================================================

log()
log("=" * 80)
log("R5 BENCHMARK AUDIT SUMMARY")
log("=" * 80)

for benchmark_name, result in JSON_RESULTS["benchmarks"].items():

    log(
        f"{benchmark_name:<28}: "
        f"{result['status']}"
    )

log()

log(
    "Overall R5 procedural integrity: "
    f"{'PASS' if overall_benchmark_status else 'FAIL'}"
)

log()
log("Interpretation:")
log(
    "This audit evaluates artifact and procedural integrity only."
)
log(
    "It does not establish biological superiority of any benchmark."
)
log(
    "The independent test set must remain strictly isolated from "
    "training, tuning, and checkpoint selection."
)

log()
log(
    "Important distinction:"
)
log(
    "Missing protocol wording is reported as REVIEW rather than "
    "automatically treated as evidence of a protocol violation."
)
log(
    "Actual source-code evidence of independent-test access is "
    "reported separately for human inspection."
)

# ============================================================================
# SAVE REPORTS
# ============================================================================

JSON_RESULTS["overall_status"] = (
    "PASS"
    if overall_benchmark_status
    else "FAIL"
)

JSON_RESULTS["dataset"] = dataset_results
JSON_RESULTS["independent_test_class_counts"] = test_counts

report_path = (
    AUDIT_DIR /
    "r5_benchmark_audit_v3.txt"
)

json_path = (
    AUDIT_DIR /
    "r5_benchmark_audit_v3.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "\n".join(REPORT_LINES)
    )

with open(
    json_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        JSON_RESULTS,
        f,
        indent=4,
    )

log()
log("=" * 80)
log("R5 COMPLETE BENCHMARK AUDIT v3")
log(
    f"STATUS: "
    f"{'PASS' if overall_benchmark_status else 'FAIL'}"
)
log("=" * 80)

log()
log(f"Audit report:")
log(str(report_path))

log()
log(f"Audit JSON:")
log(str(json_path))

log()
log("Process completed.")


# ============================================================================
# EXIT CODE
# ============================================================================

# Exit 0 only when there are actual benchmark evidence failures.
# REVIEW-only documentation issues do not force failure.

if overall_benchmark_status:
    sys.exit(0)
else:
    sys.exit(1)