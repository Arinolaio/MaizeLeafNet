"""
R5 — MobileNetV3-Small Independent Test Evaluation
====================================================

Purpose:
    Evaluate the FROZEN best MobileNetV3-Small checkpoint from R5
    on the unchanged 630-image independent test set.

IMPORTANT:
    - No training is performed.
    - No optimizer is created.
    - No scheduler is created.
    - No checkpoint selection occurs.
    - The independent test set is accessed ONLY in this script.
    - The model checkpoint was selected using validation performance.

Authoritative R5 training:
    Seed = 42
    Best epoch = 12
    Best validation accuracy = 93.9587%
    Best validation loss = 0.507231

Expected test set:
    630 images

Outputs:
    - classification report
    - confusion matrix
    - ROC/AUC data
    - ROC curve plot
    - confusion matrix plot
    - prediction CSV
    - summary JSON
    - inference timing
"""

from pathlib import Path
import csv
import json
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

import matplotlib.pyplot as plt


# ================================================================
# 1. EXPERIMENT IDENTIFICATION
# ================================================================

EXPERIMENT_NAME = "r5_mobilenetv3_small"

MODEL_NAME = "MobileNetV3-Small"

SEED = 42

BEST_EPOCH = 12

EXPECTED_TEST_SIZE = 630

DEVICE = torch.device("cpu")


# ================================================================
# 2. PROJECT PATHS
# ================================================================

# This file is located at:
#
# revision_2026/
# └── 05_benchmarks/
#     └── code/
#         └── evaluate_mobilenetv3_small_test.py

SCRIPT_DIR = Path(__file__).resolve().parent

BENCHMARK_DIR = SCRIPT_DIR.parent

REVISION_DIR = BENCHMARK_DIR.parent

PROJECT_ROOT = REVISION_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"

TEST_DIR = DATASET_DIR / "test"

CHECKPOINT_DIR = (
    BENCHMARK_DIR
    / "checkpoints"
    / "mobilenetv3_small"
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR
    / "best_model.pth"
)

RESULT_DIR = (
    BENCHMARK_DIR
    / "results"
    / "mobilenetv3_small"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 3. OUTPUT PATHS
# ================================================================

CLASSIFICATION_REPORT_TXT = (
    RESULT_DIR
    / "classification_report.txt"
)

CONFUSION_MATRIX_CSV = (
    RESULT_DIR
    / "confusion_matrix.csv"
)

CONFUSION_MATRIX_PNG = (
    RESULT_DIR
    / "confusion_matrix.png"
)

ROC_CURVE_PNG = (
    RESULT_DIR
    / "roc_curves.png"
)

ROC_DATA_CSV = (
    RESULT_DIR
    / "roc_auc_data.csv"
)

PREDICTIONS_CSV = (
    RESULT_DIR
    / "test_predictions.csv"
)

SUMMARY_JSON = (
    RESULT_DIR
    / "test_summary.json"
)

INFERENCE_TIMING_TXT = (
    RESULT_DIR
    / "inference_timing.txt"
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
# 5. VALIDATE PATHS
# ================================================================

print("=" * 72)
print("R5 — MobileNetV3-Small Independent Test Evaluation")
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

if not TEST_DIR.exists():

    raise FileNotFoundError(
        f"Independent test directory not found:\n{TEST_DIR}"
    )

if not BEST_CHECKPOINT.exists():

    raise FileNotFoundError(
        f"Best checkpoint not found:\n{BEST_CHECKPOINT}"
    )


# ================================================================
# 6. TEST TRANSFORM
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
# 7. LOAD INDEPENDENT TEST DATASET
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
        "Unexpected independent test-set size.\n"
        f"Expected: {EXPECTED_TEST_SIZE}\n"
        f"Found:    {len(test_dataset)}"
    )


# ================================================================
# 8. DATASET CLASS ORDER
# ================================================================

classes = test_dataset.classes

num_classes = len(classes)

print(
    f"Number of classes: {num_classes}"
)

print(
    f"Class order: {classes}"
)

print()


# ================================================================
# 9. TEST DATALOADER
# ================================================================

test_loader = DataLoader(

    test_dataset,

    batch_size=32,

    shuffle=False,

    num_workers=0,

    pin_memory=False,
)


# ================================================================
# 10. CREATE SAME MODEL ARCHITECTURE
# ================================================================

print("=" * 72)
print("Creating MobileNetV3-Small architecture...")
print("=" * 72)

# We create the architecture without downloading/loading
# pretrained weights here. The frozen R5 checkpoint provides
# the actual trained parameters.

model = models.mobilenet_v3_small(
    weights=None
)

in_features = (
    model.classifier[-1].in_features
)

model.classifier[-1] = nn.Linear(
    in_features,
    num_classes
)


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

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()


# ================================================================
# 12. VERIFY CHECKPOINT METADATA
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
        "  Best validation accuracy: "
        f"{checkpoint_best_val_accuracy * 100:.4f}%"
    )

if checkpoint_best_val_loss is not None:

    print(
        "  Validation loss at selected epoch: "
        f"{checkpoint_best_val_loss:.6f}"
    )

print()


# ================================================================
# 13. PARAMETER COUNT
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
# 14. FROZEN TEST EVALUATION
# ================================================================

print("=" * 72)
print("Evaluating on the independent test set...")
print("=" * 72)

all_targets = []

all_predictions = []

all_probabilities = []

all_paths = []

inference_times = []

correct = 0

total = 0

criterion = nn.CrossEntropyLoss()

total_test_loss = 0.0


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        # --------------------------------------------------------
        # Measure model inference only.
        # --------------------------------------------------------

        start_time = time.perf_counter()

        outputs = model(images)

        end_time = time.perf_counter()

        batch_inference_time = (
            end_time - start_time
        )

        inference_times.append(
            batch_inference_time
        )

        # --------------------------------------------------------
        # Loss
        # --------------------------------------------------------

        loss = criterion(
            outputs,
            labels
        )

        total_test_loss += (
            loss.item()
            * images.size(0)
        )

        # --------------------------------------------------------
        # Predictions and probabilities
        # --------------------------------------------------------

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        all_targets.extend(
            labels.cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )


# ================================================================
# 15. CONVERT RESULTS
# ================================================================

y_true = np.array(
    all_targets
)

y_pred = np.array(
    all_predictions
)

y_prob = np.array(
    all_probabilities
)

test_loss = (
    total_test_loss / total
)

test_accuracy = (
    correct / total
)


# ================================================================
# 16. CLASSIFICATION METRICS
# ================================================================

precision, recall, f1, support = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(num_classes),
        zero_division=0
    )
)

macro_precision = float(
    np.mean(precision)
)

macro_recall = float(
    np.mean(recall)
)

macro_f1 = float(
    np.mean(f1)
)

weighted_precision, weighted_recall, weighted_f1, _ = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )
)


# ================================================================
# 17. CONFUSION MATRIX
# ================================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(num_classes)
)


# ================================================================
# 18. ROC / AUC
# ================================================================

y_true_binary = label_binarize(
    y_true,
    classes=np.arange(num_classes)
)

roc_auc_per_class = {}

roc_fpr = {}

roc_tpr = {}


for class_index, class_name in enumerate(classes):

    fpr, tpr, _ = roc_curve(
        y_true_binary[:, class_index],
        y_prob[:, class_index]
    )

    auc_value = roc_auc_score(
        y_true_binary[:, class_index],
        y_prob[:, class_index]
    )

    roc_fpr[class_name] = fpr

    roc_tpr[class_name] = tpr

    roc_auc_per_class[class_name] = float(
        auc_value
    )


macro_auc = float(
    roc_auc_score(
        y_true_binary,
        y_prob,
        average="macro",
        multi_class="ovr"
    )
)

weighted_auc = float(
    roc_auc_score(
        y_true_binary,
        y_prob,
        average="weighted",
        multi_class="ovr"
    )
)


# ================================================================
# 19. INFERENCE TIMING
# ================================================================

# The recorded times are per batch, so calculate total model
# forward-pass time and divide by number of test images.

total_forward_time = sum(
    inference_times
)

average_inference_per_image = (
    total_forward_time / total
)

median_inference_per_image = np.median(
    np.repeat(
        np.array(inference_times)
        / np.array(
            [
                min(
                    test_loader.batch_size,
                    total - i * test_loader.batch_size
                )
                for i in range(
                    len(inference_times)
                )
            ]
        ),
        [
            min(
                test_loader.batch_size,
                total - i * test_loader.batch_size
            )
            for i in range(
                len(inference_times)
            )
        ]
    )
)


# ================================================================
# 20. PRINT RESULTS
# ================================================================

print("=" * 72)
print("INDEPENDENT TEST RESULTS")
print("=" * 72)

print(
    f"Test samples:       {total}"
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
    f"Macro ROC-AUC:      {macro_auc:.4f}"
)

print(
    f"Weighted ROC-AUC:   {weighted_auc:.4f}"
)

print()

print("Per-class metrics:")

for i, class_name in enumerate(classes):

    print(
        f"  {class_name}: "
        f"Precision={precision[i]:.4f}, "
        f"Recall={recall[i]:.4f}, "
        f"F1={f1[i]:.4f}, "
        f"Support={support[i]}"
    )

print()

print(
    "Confusion matrix:"
)

print(cm)

print()

print(
    f"Average inference time/image: "
    f"{average_inference_per_image:.6f} s"
)

print(
    f"Average inference time/image: "
    f"{average_inference_per_image * 1000:.3f} ms"
)

print()


# ================================================================
# 21. SAVE CLASSIFICATION REPORT
# ================================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=classes,
    digits=4,
    zero_division=0
)

with open(
    CLASSIFICATION_REPORT_TXT,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "R5 — MobileNetV3-Small "
        "Independent Test Evaluation\n"
    )

    f.write(
        "=" * 72 + "\n\n"
    )

    f.write(
        f"Model: {MODEL_NAME}\n"
    )

    f.write(
        "Pretraining: ImageNet-1K\n"
    )

    f.write(
        f"Seed: {SEED}\n"
    )

    f.write(
        f"Selected checkpoint epoch: "
        f"{checkpoint_epoch}\n"
    )

    f.write(
        f"Test samples: {total}\n\n"
    )

    f.write(report)

    f.write("\n\n")

    f.write(
        f"Test loss: {test_loss:.6f}\n"
    )

    f.write(
        f"Test accuracy: "
        f"{test_accuracy * 100:.4f}%\n"
    )

    f.write(
        f"Macro precision: "
        f"{macro_precision:.6f}\n"
    )

    f.write(
        f"Macro recall: "
        f"{macro_recall:.6f}\n"
    )

    f.write(
        f"Macro F1: "
        f"{macro_f1:.6f}\n"
    )

    f.write(
        f"Macro ROC-AUC: "
        f"{macro_auc:.6f}\n"
    )

    f.write(
        f"Weighted ROC-AUC: "
        f"{weighted_auc:.6f}\n"
    )


# ================================================================
# 22. SAVE CONFUSION MATRIX CSV
# ================================================================

with open(
    CONFUSION_MATRIX_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["True \\ Predicted"] + classes
    )

    for class_name, row in zip(
        classes,
        cm
    ):

        writer.writerow(
            [class_name] + row.tolist()
        )


# ================================================================
# 23. SAVE PREDICTIONS
# ================================================================

# ImageFolder stores:
# dataset.samples = [(path, class_index), ...]

with open(
    PREDICTIONS_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    header = [
        "image_path",
        "true_class",
        "predicted_class",
    ]

    header.extend(
        [
            f"prob_{class_name}"
            for class_name in classes
        ]
    )

    writer.writerow(header)

    for index, (
        true_label,
        predicted_label
    ) in enumerate(
        zip(
            y_true,
            y_pred
        )
    ):

        image_path = test_dataset.samples[
            index
        ][0]

        row = [
            image_path,
            classes[true_label],
            classes[predicted_label],
        ]

        row.extend(
            y_prob[index].tolist()
        )

        writer.writerow(row)


# ================================================================
# 24. SAVE ROC/AUC DATA
# ================================================================

with open(
    ROC_DATA_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "class",
        "fpr",
        "tpr",
        "auc"
    ])

    for class_name in classes:

        fpr_values = roc_fpr[
            class_name
        ]

        tpr_values = roc_tpr[
            class_name
        ]

        auc_value = roc_auc_per_class[
            class_name
        ]

        for fpr_value, tpr_value in zip(
            fpr_values,
            tpr_values
        ):

            writer.writerow([
                class_name,
                float(fpr_value),
                float(tpr_value),
                auc_value
            ])


# ================================================================
# 25. PLOT CONFUSION MATRIX
# ================================================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

image = ax.imshow(
    cm,
    interpolation="nearest"
)

ax.set_title(
    "MobileNetV3-Small — Independent Test Confusion Matrix"
)

ax.set_xlabel(
    "Predicted Class"
)

ax.set_ylabel(
    "True Class"
)

ax.set_xticks(
    np.arange(num_classes)
)

ax.set_yticks(
    np.arange(num_classes)
)

ax.set_xticklabels(
    classes,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(
    classes
)

threshold = (
    cm.max() / 2.0
)

for i in range(num_classes):

    for j in range(num_classes):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white"
            if cm[i, j] > threshold
            else "black"
        )

fig.colorbar(
    image,
    ax=ax
)

fig.tight_layout()

fig.savefig(
    CONFUSION_MATRIX_PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ================================================================
# 26. PLOT ROC CURVES
# ================================================================

fig, ax = plt.subplots(
    figsize=(8, 7)
)

for class_name in classes:

    ax.plot(
        roc_fpr[class_name],
        roc_tpr[class_name],
        label=(
            f"{class_name} "
            f"(AUC={roc_auc_per_class[class_name]:.4f})"
        )
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random"
)

ax.set_xlabel(
    "False Positive Rate"
)

ax.set_ylabel(
    "True Positive Rate"
)

ax.set_title(
    "MobileNetV3-Small — Independent Test ROC Curves"
)

ax.legend(
    loc="lower right"
)

ax.grid(
    True,
    alpha=0.3
)

fig.tight_layout()

fig.savefig(
    ROC_CURVE_PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ================================================================
# 27. SAVE INFERENCE TIMING
# ================================================================

with open(
    INFERENCE_TIMING_TXT,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "R5 — MobileNetV3-Small "
        "Inference Timing\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        "Device: CPU\n"
    )

    f.write(
        f"Test images: {total}\n"
    )

    f.write(
        f"Total forward-pass time: "
        f"{total_forward_time:.6f} s\n"
    )

    f.write(
        f"Average inference time/image: "
        f"{average_inference_per_image:.6f} s\n"
    )

    f.write(
        f"Average inference time/image: "
        f"{average_inference_per_image * 1000:.3f} ms\n"
    )

    f.write(
        f"Median inference time/image: "
        f"{median_inference_per_image:.6f} s\n"
    )

    f.write(
        f"Median inference time/image: "
        f"{median_inference_per_image * 1000:.3f} ms\n"
    )


# ================================================================
# 28. SAVE SUMMARY JSON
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

    "selected_checkpoint_epoch":
        checkpoint_epoch,

    "expected_test_size":
        EXPECTED_TEST_SIZE,

    "actual_test_size":
        total,

    "test_loss":
        float(test_loss),

    "test_accuracy":
        float(test_accuracy),

    "test_accuracy_percent":
        float(test_accuracy * 100),

    "macro_precision":
        macro_precision,

    "macro_recall":
        macro_recall,

    "macro_f1":
        macro_f1,

    "weighted_precision":
        float(weighted_precision),

    "weighted_recall":
        float(weighted_recall),

    "weighted_f1":
        float(weighted_f1),

    "macro_roc_auc":
        macro_auc,

    "weighted_roc_auc":
        weighted_auc,

    "per_class": {

        class_name: {

            "precision":
                float(precision[i]),

            "recall":
                float(recall[i]),

            "f1":
                float(f1[i]),

            "support":
                int(support[i]),

            "roc_auc":
                roc_auc_per_class[
                    class_name
                ],
        }

        for i, class_name in enumerate(
            classes
        )
    },

    "confusion_matrix":
        cm.tolist(),

    "total_parameters":
        int(total_parameters),

    "trainable_parameters":
        int(trainable_parameters),

    "average_inference_seconds_per_image":
        float(average_inference_per_image),

    "average_inference_ms_per_image":
        float(
            average_inference_per_image
            * 1000
        ),

    "median_inference_seconds_per_image":
        float(
            median_inference_per_image
        ),

    "median_inference_ms_per_image":
        float(
            median_inference_per_image
            * 1000
        ),

    "test_set_accessed_only_during_evaluation":
        True,

    "training_performed_during_evaluation":
        False,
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
    f"{macro_auc:.4f}"
)

print(
    f"Average inference/image: "
    f"{average_inference_per_image:.6f} s"
)

print()

print(
    "Results saved to:"
)

print(
    RESULT_DIR
)

print()

print(
    "Independent test evaluation used the frozen "
    f"epoch-{checkpoint_epoch} best-validation checkpoint."
)

print(
    "No training, tuning, or checkpoint selection "
    "was performed during this evaluation."
)

print("=" * 72)