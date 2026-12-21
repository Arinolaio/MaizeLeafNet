"""
R5 — SqueezeNet 1.1 Independent Test Evaluation
MaizeLeafNet Revision 2026

Evaluates the frozen best-validation SqueezeNet 1.1 checkpoint
on the unchanged 630-image independent test set.

No training, tuning, or checkpoint selection is performed.
"""

import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    classification_report,
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 32
NUM_CLASSES = 4
IMAGE_SIZE = 224

CLASS_NAMES = ["Blight", "Healthy", "Rust", "Spot"]

DEVICE = torch.device("cpu")

# ------------------------------------------------------------
# Resolve project paths
# ------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ...\PlantDiseaseClassifier\revision_2026\05_benchmarks\code
BENCHMARK_DIR = os.path.dirname(SCRIPT_DIR)

# ...\PlantDiseaseClassifier\revision_2026
REVISION_DIR = os.path.dirname(BENCHMARK_DIR)

# ...\PlantDiseaseClassifier
PROJECT_ROOT = os.path.dirname(REVISION_DIR)

TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "test")

CHECKPOINT_PATH = os.path.join(
    BENCHMARK_DIR,
    "checkpoints",
    "squeezenet",
    "best_model.pth",
)

RESULTS_DIR = os.path.join(
    BENCHMARK_DIR,
    "results",
    "squeezenet",
)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


# ============================================================
# HEADER
# ============================================================

print("=" * 72)
print("R5 — SqueezeNet 1.1 Independent Test Evaluation")
print("=" * 72)

print(f"Project root: {PROJECT_ROOT}")
print(f"Test directory: {TEST_DIR}")
print(f"Best checkpoint: {CHECKPOINT_PATH}")
print(f"Device: {DEVICE}")
print(f"Seed: {SEED}")
print()


# ============================================================
# PATH CHECKS
# ============================================================

if not os.path.isdir(TEST_DIR):
    raise FileNotFoundError(
        f"Independent test directory not found:\n{TEST_DIR}"
    )

if not os.path.isfile(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Best SqueezeNet checkpoint not found:\n{CHECKPOINT_PATH}"
    )


# ============================================================
# TEST TRANSFORM
# ============================================================

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# LOAD INDEPENDENT TEST DATASET
# ============================================================

print("Loading independent test dataset...")
print()

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False,
)

print(f"Test classes: {test_dataset.classes}")
print(f"Test images:  {len(test_dataset)}")
print()

if len(test_dataset) != 630:
    raise ValueError(
        f"Expected exactly 630 independent test images, "
        f"but found {len(test_dataset)}."
    )

if test_dataset.classes != CLASS_NAMES:
    raise ValueError(
        f"Unexpected class order.\n"
        f"Expected: {CLASS_NAMES}\n"
        f"Found:    {test_dataset.classes}"
    )

print(f"Number of classes: {NUM_CLASSES}")
print(f"Class order: {CLASS_NAMES}")
print()


# ============================================================
# CREATE SQUEEZENET 1.1 ARCHITECTURE
# ============================================================

print("=" * 72)
print("Creating SqueezeNet 1.1 architecture...")
print("=" * 72)

model = models.squeezenet1_1(weights=None)

# Replace final classifier convolution for 4 classes
model.classifier[1] = nn.Conv2d(
    512,
    NUM_CLASSES,
    kernel_size=1,
)

model.num_classes = NUM_CLASSES

model = model.to(DEVICE)


# ============================================================
# LOAD FROZEN BEST CHECKPOINT
# ============================================================

print("Loading frozen best checkpoint...")
print()

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False,
)

# ------------------------------------------------------------
# Support the checkpoint structure used by the benchmark
# ------------------------------------------------------------

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])

    checkpoint_epoch = checkpoint.get("epoch", None)
    checkpoint_seed = checkpoint.get("seed", None)
    checkpoint_best_val_acc = checkpoint.get(
        "best_val_accuracy",
        checkpoint.get("best_val_acc", None),
    )
    checkpoint_val_loss = checkpoint.get(
        "best_val_loss",
        checkpoint.get("val_loss", None),
    )

else:
    # Fallback if checkpoint is a raw state_dict
    model.load_state_dict(checkpoint)

    checkpoint_epoch = None
    checkpoint_seed = None
    checkpoint_best_val_acc = None
    checkpoint_val_loss = None


# ============================================================
# CHECKPOINT METADATA
# ============================================================

print("Checkpoint metadata:")

if checkpoint_epoch is not None:
    print(f"  Epoch: {checkpoint_epoch}")
else:
    print("  Epoch: unavailable")

if checkpoint_seed is not None:
    print(f"  Seed: {checkpoint_seed}")
else:
    print("  Seed: unavailable")

if checkpoint_best_val_acc is not None:
    print(
        f"  Best validation accuracy: "
        f"{checkpoint_best_val_acc:.4f}%"
    )
else:
    print("  Best validation accuracy: unavailable")

if checkpoint_val_loss is not None:
    print(
        f"  Validation loss at selected epoch: "
        f"{checkpoint_val_loss:.6f}"
    )
else:
    print("  Validation loss at selected epoch: unavailable")

print()


# ============================================================
# PARAMETER COUNT
# ============================================================

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"Total parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print()


# ============================================================
# EVALUATION
# ============================================================

print("=" * 72)
print("Evaluating on the independent test set...")
print("=" * 72)
print()

model.eval()

criterion = nn.CrossEntropyLoss()

all_labels = []
all_predictions = []
all_probabilities = []

total_loss = 0.0
total_samples = 0

# ------------------------------------------------------------
# Warm-up inference
# ------------------------------------------------------------

with torch.no_grad():
    warmup_inputs = torch.randn(
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
    )

    _ = model(warmup_inputs)

# ------------------------------------------------------------
# Timed evaluation
# ------------------------------------------------------------

start_total = time.perf_counter()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, labels)

        probabilities = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(outputs, dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_probabilities.append(
            probabilities.cpu().numpy()
        )

end_total = time.perf_counter()

total_inference_time = end_total - start_total

average_inference_time = (
    total_inference_time / total_samples
)


# ============================================================
# CONVERT RESULTS
# ============================================================

all_labels = np.array(all_labels)
all_predictions = np.array(all_predictions)
all_probabilities = np.concatenate(
    all_probabilities,
    axis=0,
)

test_loss = total_loss / total_samples

test_accuracy = accuracy_score(
    all_labels,
    all_predictions,
)

macro_precision, macro_recall, macro_f1, _ = (
    precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0,
    )
)


# ============================================================
# ROC-AUC
# ============================================================

macro_roc_auc = roc_auc_score(
    all_labels,
    all_probabilities,
    multi_class="ovr",
    average="macro",
)

weighted_roc_auc = roc_auc_score(
    all_labels,
    all_probabilities,
    multi_class="ovr",
    average="weighted",
)

per_class_roc_auc = roc_auc_score(
    all_labels,
    all_probabilities,
    multi_class="ovr",
    average=None,
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    all_labels,
    all_predictions,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("=" * 72)
print("INDEPENDENT TEST RESULTS")
print("=" * 72)

print(f"Test samples:       {total_samples}")
print(f"Test loss:          {test_loss:.6f}")
print(f"Test accuracy:      {test_accuracy * 100:.4f}%")
print()

print(f"Macro precision:    {macro_precision:.4f}")
print(f"Macro recall:       {macro_recall:.4f}")
print(f"Macro F1:           {macro_f1:.4f}")
print()

print(f"Macro ROC-AUC:      {macro_roc_auc:.4f}")
print(f"Weighted ROC-AUC:   {weighted_roc_auc:.4f}")
print()

print("Per-class metrics:")

for i, class_name in enumerate(CLASS_NAMES):

    class_metrics = report[class_name]

    print(
        f"  {class_name}: "
        f"Precision={class_metrics['precision']:.4f}, "
        f"Recall={class_metrics['recall']:.4f}, "
        f"F1={class_metrics['f1-score']:.4f}, "
        f"ROC-AUC={per_class_roc_auc[i]:.4f}, "
        f"Support={int(class_metrics['support'])}"
    )

print()

print("Confusion matrix:")
print(cm)
print()

print(
    f"Average inference time/image: "
    f"{average_inference_time:.6f} s"
)

print(
    f"Average inference time/image: "
    f"{average_inference_time * 1000:.3f} ms"
)

print()


# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "experiment": "R5_SqueezeNet_1.1_independent_test",
    "model": "SqueezeNet 1.1",
    "seed": SEED,
    "device": str(DEVICE),

    "dataset": {
        "training_images": 2927,
        "validation_images": 629,
        "independent_test_images": 630,
        "test_images_evaluated": total_samples,
        "class_names": CLASS_NAMES,
    },

    "checkpoint": {
        "path": CHECKPOINT_PATH,
        "epoch": checkpoint_epoch,
        "seed": checkpoint_seed,
        "best_validation_accuracy_percent":
            checkpoint_best_val_acc,
        "validation_loss_at_selected_epoch":
            checkpoint_val_loss,
    },

    "model_complexity": {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
    },

    "independent_test": {
        "loss": test_loss,
        "accuracy_percent": test_accuracy * 100,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_roc_auc": macro_roc_auc,
        "weighted_roc_auc": weighted_roc_auc,
        "average_inference_seconds":
            average_inference_time,
        "average_inference_milliseconds":
            average_inference_time * 1000,
        "confusion_matrix": cm.tolist(),
        "per_class": {},
    },

    "evaluation_protocol": {
        "independent_test_set_accessed_during_training":
            False,
        "training_performed_during_evaluation":
            False,
        "tuning_performed_during_evaluation":
            False,
        "checkpoint_selection_performed_during_evaluation":
            False,
        "checkpoint_type":
            "frozen best-validation checkpoint",
    },
}


for i, class_name in enumerate(CLASS_NAMES):

    class_metrics = report[class_name]

    results["independent_test"]["per_class"][class_name] = {
        "precision": class_metrics["precision"],
        "recall": class_metrics["recall"],
        "f1": class_metrics["f1-score"],
        "roc_auc": per_class_roc_auc[i],
        "support": int(class_metrics["support"]),
    }


results_path = os.path.join(
    RESULTS_DIR,
    "independent_test_results.json",
)

with open(
    results_path,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        results,
        f,
        indent=4,
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print("=" * 72)
print("EVALUATION COMPLETE")
print("=" * 72)

print(f"Test accuracy: {test_accuracy * 100:.4f}%")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Macro ROC-AUC: {macro_roc_auc:.4f}")
print(
    f"Average inference/image: "
    f"{average_inference_time:.6f} s"
)

print()
print(f"Results saved to:")
print(RESULTS_DIR)
print()

print(
    "Independent test evaluation used the frozen "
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