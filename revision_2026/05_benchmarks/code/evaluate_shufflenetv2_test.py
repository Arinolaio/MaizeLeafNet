"""
R5 — ShuffleNetV2 1.0x Independent Test Evaluation
===================================================

Uses ONLY the frozen best-validation checkpoint.

Training is NOT performed.
Checkpoint selection is NOT performed.
Hyperparameter tuning is NOT performed.

Independent test set:
    630 images

Classes:
    Blight
    Healthy
    Rust
    Spot

Reports:
    - Test loss
    - Test accuracy
    - Per-class precision / recall / F1
    - Macro precision / recall / F1
    - Confusion matrix
    - One-vs-rest ROC-AUC
    - Weighted ROC-AUC
    - Average inference time per image
    - Parameter count

Results are saved under:

revision_2026/
    05_benchmarks/
        results/
            shufflenetv2/
"""


# ================================================================
# IMPORTS
# ================================================================

from pathlib import Path
import json
import random
import time

import numpy as np

import torch
import torch.nn as nn

from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ================================================================
# CONFIGURATION
# ================================================================

EXPERIMENT_NAME = "r5_shufflenetv2"

MODEL_NAME = "ShuffleNetV2 1.0x"

SEED = 42

DEVICE = torch.device("cpu")

EXPECTED_TEST_SIZE = 630

EXPECTED_CLASSES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot",
]


# ================================================================
# PATHS
# ================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

BENCHMARK_DIR = SCRIPT_DIR.parent

REVISION_DIR = BENCHMARK_DIR.parent

PROJECT_ROOT = REVISION_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"

TEST_DIR = DATASET_DIR / "test"

CHECKPOINT_PATH = (
    BENCHMARK_DIR
    / "checkpoints"
    / "shufflenetv2"
    / "best_model.pth"
)

RESULTS_DIR = (
    BENCHMARK_DIR
    / "results"
    / "shufflenetv2"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# REPRODUCIBILITY
# ================================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


set_seed(SEED)


# ================================================================
# HEADER
# ================================================================

print("=" * 72)
print("R5 — ShuffleNetV2 1.0x Independent Test Evaluation")
print("=" * 72)

print(
    f"Project root: {PROJECT_ROOT}"
)

print(
    f"Test directory: {TEST_DIR}"
)

print(
    f"Best checkpoint: {CHECKPOINT_PATH}"
)

print(
    f"Device: {DEVICE}"
)

print(
    f"Seed: {SEED}"
)

print()


# ================================================================
# CHECK PATHS
# ================================================================

if not TEST_DIR.exists():

    raise FileNotFoundError(
        f"Independent test directory not found:\n"
        f"{TEST_DIR}"
    )


if not CHECKPOINT_PATH.exists():

    raise FileNotFoundError(
        f"Best checkpoint not found:\n"
        f"{CHECKPOINT_PATH}"
    )


# ================================================================
# TRANSFORM
# ================================================================

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]


test_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        IMAGENET_MEAN,
        IMAGENET_STD
    ),
])


# ================================================================
# LOAD INDEPENDENT TEST DATASET
# ================================================================

print(
    "Loading independent test dataset..."
)

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

print()

print(
    f"Test classes: {test_dataset.classes}"
)

print(
    f"Test images:  {len(test_dataset)}"
)

print()


# ================================================================
# DATASET INTEGRITY CHECKS
# ================================================================

if test_dataset.classes != EXPECTED_CLASSES:

    raise RuntimeError(
        "Unexpected test class order.\n"
        f"Expected: {EXPECTED_CLASSES}\n"
        f"Found: {test_dataset.classes}"
    )


if len(test_dataset) != EXPECTED_TEST_SIZE:

    raise RuntimeError(
        f"Expected {EXPECTED_TEST_SIZE} independent-test images, "
        f"found {len(test_dataset)}"
    )


# ================================================================
# TEST DATALOADER
# ================================================================

test_loader = torch.utils.data.DataLoader(

    test_dataset,

    batch_size=32,

    shuffle=False,

    num_workers=0,

    pin_memory=False
)


# ================================================================
# MODEL
# ================================================================

print(
    "=" * 72
)

print(
    "Creating ShuffleNetV2 1.0x architecture..."
)

print(
    "=" * 72
)


# Create architecture without downloading weights again.
try:

    model = models.shufflenet_v2_x1_0(
        weights=None
    )

except TypeError:

    model = models.shufflenet_v2_x1_0(
        pretrained=False
    )


# Replace classifier to match four disease classes.

in_features = model.fc.in_features

model.fc = nn.Linear(
    in_features,
    len(EXPECTED_CLASSES)
)

model = model.to(DEVICE)


# ================================================================
# PARAMETER COUNT
# ================================================================

total_parameters = sum(
    p.numel()
    for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


# ================================================================
# LOAD FROZEN BEST CHECKPOINT
# ================================================================

print(
    "Loading frozen best checkpoint..."
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ================================================================
# CHECKPOINT METADATA
# ================================================================

checkpoint_epoch = checkpoint.get(
    "epoch",
    None
)

checkpoint_seed = checkpoint.get(
    "seed",
    None
)

checkpoint_best_val_accuracy = checkpoint.get(
    "best_val_accuracy",
    None
)

checkpoint_best_val_loss = checkpoint.get(
    "best_val_loss",
    None
)


print()

print(
    "Checkpoint metadata:"
)

print(
    f"  Epoch: {checkpoint_epoch}"
)

print(
    f"  Seed: {checkpoint_seed}"
)

if checkpoint_best_val_accuracy is not None:

    print(
        f"  Best validation accuracy: "
        f"{checkpoint_best_val_accuracy * 100:.4f}%"
    )

if checkpoint_best_val_loss is not None:

    print(
        f"  Validation loss at selected epoch: "
        f"{checkpoint_best_val_loss:.6f}"
    )


print()

print(
    f"Total parameters:     {total_parameters:,}"
)

print(
    f"Trainable parameters: {trainable_parameters:,}"
)

print()


# ================================================================
# INDEPENDENT TEST EVALUATION
# ================================================================

print(
    "=" * 72
)

print(
    "Evaluating on the independent test set..."
)

print(
    "=" * 72
)


criterion = nn.CrossEntropyLoss()


all_labels = []

all_predictions = []

all_probabilities = []


total_test_loss = 0.0

total_samples = 0


# ---------------------------------------------------------------
# Warm-up
# ---------------------------------------------------------------

# A small warm-up avoids including first-use overhead in the
# inference-time measurement.

with torch.no_grad():

    warmup_count = 0

    for images, labels in test_loader:

        images = images.to(DEVICE)

        _ = model(images)

        warmup_count += images.size(0)

        if warmup_count >= 32:

            break


# ---------------------------------------------------------------
# Timed evaluation
# ---------------------------------------------------------------

inference_start = time.perf_counter()


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)


        outputs = model(images)


        probabilities = torch.softmax(
            outputs,
            dim=1
        )


        loss = criterion(
            outputs,
            labels
        )


        predictions = outputs.argmax(
            dim=1
        )


        batch_size = labels.size(0)


        total_test_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size


        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )


inference_end = time.perf_counter()


# ================================================================
# BASIC METRICS
# ================================================================

all_labels_np = np.array(
    all_labels
)

all_predictions_np = np.array(
    all_predictions
)

all_probabilities_np = np.array(
    all_probabilities
)


test_loss = (
    total_test_loss
    / total_samples
)


test_accuracy = accuracy_score(
    all_labels_np,
    all_predictions_np
)


# ================================================================
# PRECISION / RECALL / F1
# ================================================================

precision_macro, recall_macro, f1_macro, _ = (
    precision_recall_fscore_support(
        all_labels_np,
        all_predictions_np,
        average="macro",
        zero_division=0
    )
)


precision_weighted, recall_weighted, f1_weighted, _ = (
    precision_recall_fscore_support(
        all_labels_np,
        all_predictions_np,
        average="weighted",
        zero_division=0
    )
)


# ================================================================
# CLASSIFICATION REPORT
# ================================================================

report = classification_report(

    all_labels_np,

    all_predictions_np,

    labels=list(
        range(len(EXPECTED_CLASSES))
    ),

    target_names=EXPECTED_CLASSES,

    output_dict=True,

    zero_division=0
)


# ================================================================
# CONFUSION MATRIX
# ================================================================

cm = confusion_matrix(

    all_labels_np,

    all_predictions_np,

    labels=list(
        range(len(EXPECTED_CLASSES))
    )
)


# ================================================================
# ROC-AUC
# ================================================================

try:

    macro_roc_auc = roc_auc_score(

        all_labels_np,

        all_probabilities_np,

        multi_class="ovr",

        average="macro"
    )

    weighted_roc_auc = roc_auc_score(

        all_labels_np,

        all_probabilities_np,

        multi_class="ovr",

        average="weighted"
    )

    per_class_roc_auc = {}

    for class_index, class_name in enumerate(
        EXPECTED_CLASSES
    ):

        binary_labels = (
            all_labels_np == class_index
        ).astype(int)

        per_class_roc_auc[class_name] = (
            roc_auc_score(
                binary_labels,
                all_probabilities_np[:, class_index]
            )
        )

except ValueError:

    macro_roc_auc = None

    weighted_roc_auc = None

    per_class_roc_auc = {
        class_name: None
        for class_name in EXPECTED_CLASSES
    }


# ================================================================
# INFERENCE TIME
# ================================================================

total_inference_time = (
    inference_end
    - inference_start
)


average_inference_time = (
    total_inference_time
    / total_samples
)


average_inference_ms = (
    average_inference_time
    * 1000
)


# ================================================================
# PRINT RESULTS
# ================================================================

print()

print(
    "=" * 72
)

print(
    "INDEPENDENT TEST RESULTS"
)

print(
    "=" * 72
)

print(
    f"Test samples:       {total_samples}"
)

print(
    f"Test loss:          {test_loss:.6f}"
)

print(
    f"Test accuracy:      {test_accuracy * 100:.4f}%"
)

print()

print(
    f"Macro precision:    {precision_macro:.4f}"
)

print(
    f"Macro recall:       {recall_macro:.4f}"
)

print(
    f"Macro F1:           {f1_macro:.4f}"
)

print()

if macro_roc_auc is not None:

    print(
        f"Macro ROC-AUC:      {macro_roc_auc:.4f}"
    )

    print(
        f"Weighted ROC-AUC:   {weighted_roc_auc:.4f}"
    )

else:

    print(
        "Macro ROC-AUC:      unavailable"
    )

    print(
        "Weighted ROC-AUC:   unavailable"
    )

print()

print(
    "Per-class metrics:"
)


for class_name in EXPECTED_CLASSES:

    class_metrics = report[
        class_name
    ]

    class_roc_auc = (
        per_class_roc_auc[class_name]
    )

    if class_roc_auc is not None:

        print(
            f"  {class_name}: "
            f"Precision={class_metrics['precision']:.4f}, "
            f"Recall={class_metrics['recall']:.4f}, "
            f"F1={class_metrics['f1-score']:.4f}, "
            f"ROC-AUC={class_roc_auc:.4f}, "
            f"Support={int(class_metrics['support'])}"
        )

    else:

        print(
            f"  {class_name}: "
            f"Precision={class_metrics['precision']:.4f}, "
            f"Recall={class_metrics['recall']:.4f}, "
            f"F1={class_metrics['f1-score']:.4f}, "
            f"ROC-AUC=N/A, "
            f"Support={int(class_metrics['support'])}"
        )


print()

print(
    "Confusion matrix:"
)

print(cm)


print()

print(
    f"Average inference time/image: "
    f"{average_inference_time:.6f} s"
)

print(
    f"Average inference time/image: "
    f"{average_inference_ms:.3f} ms"
)


# ================================================================
# SAVE RESULTS
# ================================================================

results = {

    "experiment": EXPERIMENT_NAME,

    "model": MODEL_NAME,

    "seed": SEED,

    "device": str(DEVICE),

    "test_samples": int(total_samples),

    "num_classes": len(EXPECTED_CLASSES),

    "class_order": EXPECTED_CLASSES,

    "checkpoint": str(
        CHECKPOINT_PATH
    ),

    "checkpoint_epoch": (
        int(checkpoint_epoch)
        if checkpoint_epoch is not None
        else None
    ),

    "checkpoint_seed": (
        int(checkpoint_seed)
        if checkpoint_seed is not None
        else None
    ),

    "best_validation_accuracy": (
        float(checkpoint_best_val_accuracy)
        if checkpoint_best_val_accuracy is not None
        else None
    ),

    "validation_loss_at_selected_epoch": (
        float(checkpoint_best_val_loss)
        if checkpoint_best_val_loss is not None
        else None
    ),

    "total_parameters": int(
        total_parameters
    ),

    "trainable_parameters": int(
        trainable_parameters
    ),

    "test_loss": float(
        test_loss
    ),

    "test_accuracy": float(
        test_accuracy
    ),

    "macro_precision": float(
        precision_macro
    ),

    "macro_recall": float(
        recall_macro
    ),

    "macro_f1": float(
        f1_macro
    ),

    "weighted_precision": float(
        precision_weighted
    ),

    "weighted_recall": float(
        recall_weighted
    ),

    "weighted_f1": float(
        f1_weighted
    ),

    "macro_roc_auc": (
        float(macro_roc_auc)
        if macro_roc_auc is not None
        else None
    ),

    "weighted_roc_auc": (
        float(weighted_roc_auc)
        if weighted_roc_auc is not None
        else None
    ),

    "per_class_metrics": {},

    "confusion_matrix": cm.tolist(),

    "average_inference_time_seconds": float(
        average_inference_time
    ),

    "average_inference_time_ms": float(
        average_inference_ms
    ),

    "training_performed_during_evaluation": False,

    "tuning_performed_during_evaluation": False,

    "checkpoint_selection_performed_during_evaluation": False,

    "independent_test_used_during_training": False,
}


# Add per-class metrics.

for class_name in EXPECTED_CLASSES:

    class_metrics = report[
        class_name
    ]

    results[
        "per_class_metrics"
    ][class_name] = {

        "precision": float(
            class_metrics["precision"]
        ),

        "recall": float(
            class_metrics["recall"]
        ),

        "f1": float(
            class_metrics["f1-score"]
        ),

        "support": int(
            class_metrics["support"]
        ),

        "roc_auc": (
            float(
                per_class_roc_auc[class_name]
            )
            if per_class_roc_auc[class_name]
            is not None
            else None
        ),
    }


# ---------------------------------------------------------------
# Main JSON
# ---------------------------------------------------------------

results_json = (
    RESULTS_DIR
    / "independent_test_results.json"
)


with open(
    results_json,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# ---------------------------------------------------------------
# Classification report JSON
# ---------------------------------------------------------------

report_json = (
    RESULTS_DIR
    / "classification_report.json"
)


with open(
    report_json,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# ---------------------------------------------------------------
# Confusion matrix CSV
# ---------------------------------------------------------------

confusion_csv = (
    RESULTS_DIR
    / "confusion_matrix.csv"
)


with open(
    confusion_csv,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "Actual/Predicted,"
        + ",".join(EXPECTED_CLASSES)
        + "\n"
    )

    for class_name, row in zip(
        EXPECTED_CLASSES,
        cm
    ):

        f.write(
            class_name
            + ","
            + ",".join(
                str(int(value))
                for value in row
            )
            + "\n"
        )


# ================================================================
# FINAL MESSAGE
# ================================================================

print()

print(
    "=" * 72
)

print(
    "EVALUATION COMPLETE"
)

print(
    "=" * 72
)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.4f}%"
)

print(
    f"Macro F1: "
    f"{f1_macro:.4f}"
)

if macro_roc_auc is not None:

    print(
        f"Macro ROC-AUC: "
        f"{macro_roc_auc:.4f}"
    )

print(
    f"Average inference/image: "
    f"{average_inference_time:.6f} s"
)

print()

print(
    "Results saved to:"
)

print(
    RESULTS_DIR
)

print()

print(
    f"Independent test evaluation used the "
    f"frozen epoch-{checkpoint_epoch} "
    f"best-validation checkpoint."
)

print(
    "No training, tuning, or checkpoint selection "
    "was performed during this evaluation."
)

print(
    "Independent test evaluation is complete."
)

print(
    "=" * 72
)