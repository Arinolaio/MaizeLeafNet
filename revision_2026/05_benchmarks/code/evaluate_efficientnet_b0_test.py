"""
R5 — EfficientNet-B0 Independent Test Evaluation
=================================================

Purpose:
    Evaluate the frozen best EfficientNet-B0 benchmark checkpoint
    on the unchanged 630-image independent test set.

IMPORTANT:
    - Seed 42.
    - CPU evaluation.
    - Frozen best-validation checkpoint ONLY.
    - No training.
    - No tuning.
    - No checkpoint selection.
    - Independent test set is accessed ONLY here.
    - Results are saved for R5 audit.

Expected:
    Test images: 630
    Classes: Blight, Healthy, Rust, Spot
    Best checkpoint epoch: 14
    Best validation accuracy: 96.5024%
"""

from pathlib import Path
import json
import random
import time
import csv

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


# ================================================================
# 1. CONFIGURATION
# ================================================================

EXPERIMENT_NAME = "r5_efficientnet_b0"

MODEL_NAME = "EfficientNet-B0"

SEED = 42

DEVICE = torch.device("cpu")

EXPECTED_TEST_SIZE = 630

EXPECTED_BEST_EPOCH = 14

EXPECTED_BEST_VAL_ACCURACY = 0.965024

BATCH_SIZE = 32

NUM_WORKERS = 0


# ================================================================
# 2. PATHS
# ================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

BENCHMARK_DIR = SCRIPT_DIR.parent

REVISION_DIR = BENCHMARK_DIR.parent

PROJECT_ROOT = REVISION_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"

TEST_DIR = DATASET_DIR / "test"

CHECKPOINT_DIR = (
    BENCHMARK_DIR
    / "checkpoints"
    / "efficientnet_b0"
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR
    / "best_model.pth"
)

RESULT_DIR = (
    BENCHMARK_DIR
    / "results"
    / "efficientnet_b0"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 3. OUTPUT FILES
# ================================================================

SUMMARY_JSON = (
    RESULT_DIR
    / "independent_test_summary.json"
)

CLASSIFICATION_REPORT_JSON = (
    RESULT_DIR
    / "classification_report.json"
)

CONFUSION_MATRIX_CSV = (
    RESULT_DIR
    / "confusion_matrix.csv"
)

PREDICTIONS_CSV = (
    RESULT_DIR
    / "predictions.csv"
)

ROC_DATA_JSON = (
    RESULT_DIR
    / "roc_auc_data.json"
)

INFERENCE_TIMING_JSON = (
    RESULT_DIR
    / "inference_timing.json"
)


# ================================================================
# 4. REPRODUCIBILITY
# ================================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


set_seed(SEED)


# ================================================================
# 5. HEADER
# ================================================================

print("=" * 72)
print("R5 — EfficientNet-B0 Independent Test Evaluation")
print("=" * 72)

print(
    f"Project root: {PROJECT_ROOT}"
)

print(
    f"Test directory: {TEST_DIR}"
)

print(
    f"Best checkpoint: {BEST_CHECKPOINT}"
)

print(
    f"Device: {DEVICE}"
)

print(
    f"Seed: {SEED}"
)

print()


# ================================================================
# 6. VALIDATE PATHS
# ================================================================

if not TEST_DIR.exists():

    raise FileNotFoundError(
        f"Independent test directory not found:\n{TEST_DIR}"
    )

if not BEST_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"Best checkpoint not found:\n{BEST_CHECKPOINT}"
    )


# ================================================================
# 7. TEST TRANSFORM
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
# 8. LOAD INDEPENDENT TEST DATASET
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


if len(test_dataset) != EXPECTED_TEST_SIZE:

    raise RuntimeError(
        f"Unexpected test size. "
        f"Expected {EXPECTED_TEST_SIZE}, "
        f"found {len(test_dataset)}."
    )


EXPECTED_CLASSES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot",
]


if test_dataset.classes != EXPECTED_CLASSES:

    raise RuntimeError(
        "Unexpected class order.\n"
        f"Expected: {EXPECTED_CLASSES}\n"
        f"Found:    {test_dataset.classes}"
    )


print(
    f"Number of classes: {len(test_dataset.classes)}"
)

print(
    f"Class order: {test_dataset.classes}"
)

print()


# ================================================================
# 9. TEST DATALOADER
# ================================================================

test_loader = torch.utils.data.DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=False
)


# ================================================================
# 10. CREATE EFFICIENTNET-B0
# ================================================================

print("=" * 72)
print("Creating EfficientNet-B0 architecture...")
print("=" * 72)

model = models.efficientnet_b0(
    weights=None
)

in_features = (
    model.classifier[-1].in_features
)

model.classifier[-1] = nn.Linear(
    in_features,
    len(test_dataset.classes)
)

model = model.to(DEVICE)


# ================================================================
# 11. LOAD FROZEN BEST CHECKPOINT
# ================================================================

print(
    "Loading frozen best checkpoint..."
)

checkpoint = torch.load(
    BEST_CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)


# ---------------------------------------------------------------
# Validate checkpoint metadata
# ---------------------------------------------------------------

checkpoint_epoch = checkpoint.get(
    "epoch"
)

checkpoint_seed = checkpoint.get(
    "seed"
)

checkpoint_best_val_accuracy = checkpoint.get(
    "best_val_accuracy"
)

checkpoint_best_val_loss = checkpoint.get(
    "best_val_loss"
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

print(
    f"  Best validation accuracy: "
    f"{checkpoint_best_val_accuracy * 100:.4f}%"
)

print(
    f"  Validation loss at selected epoch: "
    f"{checkpoint_best_val_loss:.6f}"
)

print()


# ---------------------------------------------------------------
# Safety checks
# ---------------------------------------------------------------

if checkpoint_epoch != EXPECTED_BEST_EPOCH:

    raise RuntimeError(
        "Unexpected checkpoint epoch.\n"
        f"Expected: {EXPECTED_BEST_EPOCH}\n"
        f"Found:    {checkpoint_epoch}"
    )


if checkpoint_seed != SEED:

    raise RuntimeError(
        "Unexpected checkpoint seed.\n"
        f"Expected: {SEED}\n"
        f"Found:    {checkpoint_seed}"
    )


if abs(
    checkpoint_best_val_accuracy
    - EXPECTED_BEST_VAL_ACCURACY
) > 1e-6:

    raise RuntimeError(
        "Unexpected best validation accuracy."
    )


model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ================================================================
# 12. PARAMETER COUNT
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

print(
    f"Total parameters:     {total_parameters:,}"
)

print(
    f"Trainable parameters: {trainable_parameters:,}"
)

print()


# ================================================================
# 13. INDEPENDENT TEST EVALUATION
# ================================================================

print("=" * 72)
print("Evaluating on the independent test set...")
print("=" * 72)

criterion = nn.CrossEntropyLoss()

all_labels = []

all_predictions = []

all_probabilities = []

running_loss = 0.0

total_samples = 0


# ================================================================
# 14. INFERENCE TIMING
# ================================================================

timing_total = 0.0

timing_samples = 0


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)


        # --------------------------------------------------------
        # Timed forward pass
        # --------------------------------------------------------

        start_time = time.perf_counter()

        outputs = model(images)

        end_time = time.perf_counter()

        batch_inference_time = (
            end_time - start_time
        )

        timing_total += (
            batch_inference_time
        )

        timing_samples += (
            images.size(0)
        )


        # --------------------------------------------------------
        # Loss
        # --------------------------------------------------------

        loss = criterion(
            outputs,
            labels
        )

        running_loss += (
            loss.item()
            * images.size(0)
        )

        total_samples += (
            labels.size(0)
        )


        # --------------------------------------------------------
        # Predictions / probabilities
        # --------------------------------------------------------

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = outputs.argmax(
            dim=1
        )


        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )


# ================================================================
# 15. BASIC METRICS
# ================================================================

y_true = np.array(
    all_labels
)

y_pred = np.array(
    all_predictions
)

y_prob = np.array(
    all_probabilities
)


test_loss = (
    running_loss
    / total_samples
)

test_accuracy = accuracy_score(
    y_true,
    y_pred
)


# ================================================================
# 16. PRECISION / RECALL / F1
# ================================================================

precision, recall, f1, support = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(
            range(
                len(test_dataset.classes)
            )
        ),
        average=None,
        zero_division=0
    )
)


macro_precision = (
    precision.mean()
)

macro_recall = (
    recall.mean()
)

macro_f1 = (
    f1.mean()
)


# ================================================================
# 17. CLASSIFICATION REPORT
# ================================================================

report = classification_report(

    y_true,

    y_pred,

    target_names=test_dataset.classes,

    output_dict=True,

    zero_division=0
)


# ================================================================
# 18. CONFUSION MATRIX
# ================================================================

cm = confusion_matrix(

    y_true,

    y_pred,

    labels=list(
        range(
            len(test_dataset.classes)
        )
    )
)


# ================================================================
# 19. ROC-AUC
# ================================================================

y_true_binary = label_binarize(
    y_true,
    classes=list(
        range(
            len(test_dataset.classes)
        )
    )
)


macro_roc_auc = roc_auc_score(

    y_true_binary,

    y_prob,

    average="macro",

    multi_class="ovr"
)


weighted_roc_auc = roc_auc_score(

    y_true_binary,

    y_prob,

    average="weighted",

    multi_class="ovr"
)


# ================================================================
# 20. PER-CLASS ROC-AUC
# ================================================================

per_class_roc_auc = {}

for index, class_name in enumerate(
    test_dataset.classes
):

    per_class_roc_auc[class_name] = (
        roc_auc_score(
            y_true_binary[:, index],
            y_prob[:, index]
        )
    )


# ================================================================
# 21. INFERENCE TIME
# ================================================================

average_inference_time = (
    timing_total
    / timing_samples
)

average_inference_ms = (
    average_inference_time
    * 1000
)


# ================================================================
# 22. DISPLAY RESULTS
# ================================================================

print("=" * 72)
print("INDEPENDENT TEST RESULTS")
print("=" * 72)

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
    f"Macro precision:    {macro_precision:.4f}"
)

print(
    f"Macro recall:       {macro_recall:.4f}"
)

print(
    f"Macro F1:           {macro_f1:.4f}"
)

print()

print(
    f"Macro ROC-AUC:      {macro_roc_auc:.4f}"
)

print(
    f"Weighted ROC-AUC:   {weighted_roc_auc:.4f}"
)

print()

print(
    "Per-class metrics:"
)

for index, class_name in enumerate(
    test_dataset.classes
):

    print(
        f"  {class_name}: "
        f"Precision={precision[index]:.4f}, "
        f"Recall={recall[index]:.4f}, "
        f"F1={f1[index]:.4f}, "
        f"ROC-AUC={per_class_roc_auc[class_name]:.4f}, "
        f"Support={support[index]}"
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

print()


# ================================================================
# 23. SAVE CLASSIFICATION REPORT
# ================================================================

with open(
    CLASSIFICATION_REPORT_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# ================================================================
# 24. SAVE CONFUSION MATRIX
# ================================================================

with open(
    CONFUSION_MATRIX_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["Actual \\ Predicted"]
        + test_dataset.classes
    )

    for index, row in enumerate(cm):

        writer.writerow(
            [test_dataset.classes[index]]
            + row.tolist()
        )


# ================================================================
# 25. SAVE PREDICTIONS
# ================================================================

with open(
    PREDICTIONS_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    fieldnames = [
        "index",
        "true_label",
        "predicted_label",
        "correct",
    ]

    for class_name in test_dataset.classes:

        fieldnames.append(
            f"prob_{class_name}"
        )

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for index in range(
        len(y_true)
    ):

        row = {

            "index":
                index,

            "true_label":
                test_dataset.classes[
                    y_true[index]
                ],

            "predicted_label":
                test_dataset.classes[
                    y_pred[index]
                ],

            "correct":
                bool(
                    y_true[index]
                    == y_pred[index]
                ),
        }

        for class_index, class_name in enumerate(
            test_dataset.classes
        ):

            row[
                f"prob_{class_name}"
            ] = float(
                y_prob[
                    index,
                    class_index
                ]
            )

        writer.writerow(row)


# ================================================================
# 26. SAVE ROC/AUC DATA
# ================================================================

roc_data = {

    "classes":
        test_dataset.classes,

    "macro_roc_auc":
        float(macro_roc_auc),

    "weighted_roc_auc":
        float(weighted_roc_auc),

    "per_class_roc_auc":
        {
            key: float(value)
            for key, value
            in per_class_roc_auc.items()
        },

}


with open(
    ROC_DATA_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        roc_data,
        f,
        indent=4
    )


# ================================================================
# 27. SAVE INFERENCE TIMING
# ================================================================

timing_data = {

    "device":
        str(DEVICE),

    "total_test_samples":
        int(timing_samples),

    "total_forward_pass_time_seconds":
        float(timing_total),

    "average_inference_time_seconds":
        float(average_inference_time),

    "average_inference_time_ms":
        float(average_inference_ms),

}


with open(
    INFERENCE_TIMING_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        timing_data,
        f,
        indent=4
    )


# ================================================================
# 28. SAVE MASTER SUMMARY
# ================================================================

summary = {

    "experiment":
        EXPERIMENT_NAME,

    "model":
        MODEL_NAME,

    "pretrained":
        True,

    "pretrained_source":
        "ImageNet-1K",

    "seed":
        SEED,

    "device":
        str(DEVICE),

    "test_samples":
        int(total_samples),

    "test_loss":
        float(test_loss),

    "test_accuracy":
        float(test_accuracy),

    "test_accuracy_percent":
        float(test_accuracy * 100),

    "macro_precision":
        float(macro_precision),

    "macro_recall":
        float(macro_recall),

    "macro_f1":
        float(macro_f1),

    "macro_roc_auc":
        float(macro_roc_auc),

    "weighted_roc_auc":
        float(weighted_roc_auc),

    "per_class_precision":
        {
            test_dataset.classes[i]:
                float(precision[i])
            for i in range(
                len(test_dataset.classes)
            )
        },

    "per_class_recall":
        {
            test_dataset.classes[i]:
                float(recall[i])
            for i in range(
                len(test_dataset.classes)
            )
        },

    "per_class_f1":
        {
            test_dataset.classes[i]:
                float(f1[i])
            for i in range(
                len(test_dataset.classes)
            )
        },

    "per_class_support":
        {
            test_dataset.classes[i]:
                int(support[i])
            for i in range(
                len(test_dataset.classes)
            )
        },

    "per_class_roc_auc":
        {
            key: float(value)
            for key, value
            in per_class_roc_auc.items()
        },

    "confusion_matrix":
        cm.tolist(),

    "total_parameters":
        int(total_parameters),

    "trainable_parameters":
        int(trainable_parameters),

    "checkpoint_epoch":
        int(checkpoint_epoch),

    "checkpoint_seed":
        int(checkpoint_seed),

    "checkpoint_best_validation_accuracy":
        float(checkpoint_best_val_accuracy),

    "checkpoint_best_validation_accuracy_percent":
        float(
            checkpoint_best_val_accuracy
            * 100
        ),

    "checkpoint_validation_loss":
        float(checkpoint_best_val_loss),

    "average_inference_time_seconds":
        float(average_inference_time),

    "average_inference_time_ms":
        float(average_inference_ms),

    "training_performed_during_evaluation":
        False,

    "checkpoint_selection_performed":
        False,

    "tuning_performed":
        False,

    "independent_test_used":
        True,

}


with open(
    SUMMARY_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )


# ================================================================
# 29. FINAL MESSAGE
# ================================================================

print("=" * 72)
print("EVALUATION COMPLETE")
print("=" * 72)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.4f}%"
)

print(
    f"Macro F1: "
    f"{macro_f1:.4f}"
)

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
    f"Results saved to:"
)

print(
    f"{RESULT_DIR}"
)

print()

print(
    "Independent test evaluation used the "
    f"frozen epoch-{checkpoint_epoch} "
    "best-validation checkpoint."
)

print(
    "No training, tuning, or checkpoint selection "
    "was performed during this evaluation."
)

print(
    "Independent test evaluation is complete."
)

print("=" * 72)