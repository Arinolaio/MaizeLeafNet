# =============================================================================
# MAIZELEAFNET v1.0
# R4 SEED 42 INDEPENDENT TEST EVALUATION
# WITH ROC / AUC ANALYSIS
# =============================================================================
#
# Purpose:
#   Re-evaluate the frozen authoritative seed-42 checkpoint from:
#
#       train4v2_rerun_2026_08
#
#   using the same independent-test protocol used for R4 seeds:
#
#       Seed 123
#       Seed 2026
#
# Added analysis:
#   - Per-class ROC-AUC
#   - Macro ROC-AUC
#   - Micro ROC-AUC
#
# ROC/AUC is calculated from the model's softmax probabilities using
# one-vs-rest classification.
#
# IMPORTANT:
#   - No training
#   - No optimizer
#   - No scheduler
#   - No checkpoint selection
#   - No test-set tuning
#   - No test-set modification
#   - Test set is used ONLY for independent evaluation
#
# =============================================================================


import os
import json
import csv
import time

import numpy as np

import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score
)


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

SEED = 42

BATCH_SIZE = 32
NUM_CLASSES = 4

CLASS_NAMES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot"
]

DEVICE = torch.device("cpu")


# =============================================================================
# 2. PATHS
# =============================================================================

PROJECT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# -------------------------------------------------------------------------
# Dataset
# -------------------------------------------------------------------------

TEST_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "test"
)

# -------------------------------------------------------------------------
# Authoritative seed-42 experiment
# -------------------------------------------------------------------------

EXPERIMENT_DIR = os.path.join(
    PROJECT_DIR,
    "experiments",
    "train4v2_rerun_2026_08"
)

CHECKPOINT_PATH = os.path.join(
    EXPERIMENT_DIR,
    "best_model.pth"
)

# -------------------------------------------------------------------------
# New output location for the AUC-enabled seed-42 evaluation
# -------------------------------------------------------------------------

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "independent_test",
    "seed_42_auc"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)
# -------------------------------------------------------------------------
# Authoritative seed-42 experiment
# -------------------------------------------------------------------------

EXPERIMENT_DIR = os.path.abspath(
    os.path.join(
        PROJECT_DIR,
        "experiments",
        "train4v2_rerun_2026_08"
    )
)

CHECKPOINT_PATH = os.path.join(
    EXPERIMENT_DIR,
    "best_model.pth"
)

# -------------------------------------------------------------------------
# New output directory for the AUC-inclusive audit.
#
# Existing seed-42 independent-test results are NOT overwritten.
# -------------------------------------------------------------------------

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "independent_test",
    "seed_42_auc"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================================
# 3. REPRODUCIBILITY
# =============================================================================

torch.manual_seed(SEED)
np.random.seed(SEED)


# =============================================================================
# 4. EXACT MODEL ARCHITECTURE
# =============================================================================

class PlantCNN(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.SiLU(inplace=True),

            nn.Conv2d(
                in_channels=32,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.SiLU(inplace=True),

            nn.Dropout2d(0.10),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.SiLU(inplace=True),

            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.SiLU(inplace=True),

            nn.Dropout2d(0.10),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(128),

            nn.SiLU(inplace=True),

            nn.Conv2d(
                in_channels=128,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(128),

            nn.SiLU(inplace=True),

            nn.Dropout2d(0.15),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(256),

            nn.SiLU(inplace=True),

            nn.Conv2d(
                in_channels=256,
                out_channels=256,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(256),

            nn.SiLU(inplace=True),

            nn.Dropout2d(0.20),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                256,
                256
            ),

            nn.SiLU(inplace=True),

            nn.Dropout(0.5),

            nn.Linear(
                256,
                64
            ),

            nn.SiLU(inplace=True),

            nn.Dropout(0.3),

            nn.Linear(
                64,
                num_classes
            )
        )

        self._initialize_weights()

    def _initialize_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_in"
                )

            elif isinstance(m, nn.BatchNorm2d):

                nn.init.ones_(
                    m.weight
                )

                nn.init.zeros_(
                    m.bias
                )

            elif isinstance(m, nn.Linear):

                nn.init.normal_(
                    m.weight,
                    0,
                    0.01
                )

                nn.init.zeros_(
                    m.bias
                )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# =============================================================================
# 5. HEADER
# =============================================================================

print("=" * 78)
print("MAIZELEAFNET v1.0")
print("R4 SEED 42 INDEPENDENT TEST EVALUATION")
print("WITH ROC / AUC ANALYSIS")
print("=" * 78)

print(f"Device           : {DEVICE}")
print(f"Test directory   : {TEST_DIR}")
print(f"Checkpoint       : {CHECKPOINT_PATH}")
print(f"Output directory : {OUTPUT_DIR}")


# =============================================================================
# 6. VERIFY FILES
# =============================================================================

if not os.path.isdir(TEST_DIR):

    raise FileNotFoundError(
        f"\nTEST DIRECTORY NOT FOUND:\n{TEST_DIR}"
    )


if not os.path.isfile(CHECKPOINT_PATH):

    raise FileNotFoundError(
        f"\nBEST CHECKPOINT NOT FOUND:\n{CHECKPOINT_PATH}"
    )


# =============================================================================
# 7. EXACT TEST PREPROCESSING
# =============================================================================

test_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# =============================================================================
# 8. LOAD TEST DATASET
# =============================================================================

test_data = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

print("\nTest dataset:")

print(
    f"  Number of images : {len(test_data)}"
)

print(
    f"  Classes          : {test_data.classes}"
)

print(
    f"  Class mapping     : {test_data.class_to_idx}"
)


# =============================================================================
# 9. VERIFY TEST DATASET
# =============================================================================

EXPECTED_TEST_IMAGES = 630

if len(test_data) != EXPECTED_TEST_IMAGES:

    raise RuntimeError(
        "\nTEST DATASET SIZE ERROR.\n"
        f"Expected: {EXPECTED_TEST_IMAGES}\n"
        f"Found: {len(test_data)}\n\n"
        "DO NOT CONTINUE."
    )


expected_mapping = {
    "Blight": 0,
    "Healthy": 1,
    "Rust": 2,
    "Spot": 3
}

if test_data.class_to_idx != expected_mapping:

    raise RuntimeError(
        "\nCLASS MAPPING ERROR.\n\n"
        f"Expected:\n{expected_mapping}\n\n"
        f"Found:\n{test_data.class_to_idx}\n\n"
        "DO NOT CONTINUE."
    )


# =============================================================================
# 10. TEST DATALOADER
# =============================================================================

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)


# =============================================================================
# 11. CREATE MODEL
# =============================================================================

model = PlantCNN(
    num_classes=NUM_CLASSES
)

model.to(DEVICE)


# =============================================================================
# 12. LOAD FROZEN CHECKPOINT
# =============================================================================

print("\nLoading frozen checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)


# =============================================================================
# 13. VERIFY CHECKPOINT STRUCTURE
# =============================================================================

required_keys = [
    "model_state_dict",
    "epoch",
    "accuracy",
    "loss",
    "classes",
    "parameters",
    "trainable_parameters",
    "model_size_MB"
]

missing_keys = [
    key
    for key in required_keys
    if key not in checkpoint
]

if missing_keys:

    raise RuntimeError(
        "\nCHECKPOINT STRUCTURE ERROR.\n"
        f"Missing keys: {missing_keys}"
    )


# =============================================================================
# 14. VERIFY CHECKPOINT METADATA
# =============================================================================

print("\nCheckpoint metadata:")

print(
    f"  Experiment        : "
    f"{checkpoint['experiment']}"
)

print(
    f"  Epoch             : "
    f"{checkpoint['epoch']}"
)

print(
    f"  Validation acc    : "
    f"{checkpoint['accuracy']:.4f}%"
)

print(
    f"  Validation loss   : "
    f"{checkpoint['loss']:.6f}"
)

print(
    f"  Parameters        : "
    f"{checkpoint['parameters']:,}"
)

print(
    f"  Model size        : "
    f"{checkpoint['model_size_MB']:.2f} MB"
)

print(
    f"  Classes           : "
    f"{checkpoint['classes']}"
)


# =============================================================================
# 15. VERIFY EXPECTED AUTHORITATIVE CHECKPOINT
# =============================================================================

if checkpoint["experiment"] != "train4v2_rerun_2026_08":

    raise RuntimeError(
        "\nWRONG EXPERIMENT CHECKPOINT.\n"
        f"Found: {checkpoint['experiment']}"
    )


if checkpoint["epoch"] != 35:

    raise RuntimeError(
        "\nUNEXPECTED CHECKPOINT EPOCH.\n"
        f"Expected epoch 35, found epoch "
        f"{checkpoint['epoch']}"
    )


if abs(
    checkpoint["accuracy"] - 91.26
) > 0.01:

    raise RuntimeError(
        "\nUNEXPECTED CHECKPOINT ACCURACY.\n"
        f"Expected approximately 91.26%, "
        f"found {checkpoint['accuracy']:.4f}%"
    )


if checkpoint["classes"] != CLASS_NAMES:

    raise RuntimeError(
        "\nCHECKPOINT CLASS ORDER DOES NOT MATCH TEST SET."
    )


# =============================================================================
# 16. LOAD MODEL PARAMETERS
# =============================================================================

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nFrozen checkpoint loaded successfully.")


# =============================================================================
# 17. VERIFY MODEL PARAMETER COUNT
# =============================================================================

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(
    f"Model parameters    : {total_params:,}"
)

print(
    f"Trainable parameters: {trainable_params:,}"
)

if total_params != 1_255_716:

    raise RuntimeError(
        "\nMODEL PARAMETER COUNT MISMATCH.\n"
        f"Expected: 1,255,716\n"
        f"Found: {total_params:,}"
    )


# =============================================================================
# 18. INDEPENDENT TEST INFERENCE
# =============================================================================

print("\nStarting independent test evaluation...")

all_targets = []
all_predictions = []
all_probabilities = []

inference_start = time.time()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_targets.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


inference_end = time.time()

total_inference_time = (
    inference_end -
    inference_start
)

average_inference_time = (
    total_inference_time /
    len(test_data)
)


# =============================================================================
# 19. CONVERT ARRAYS
# =============================================================================

all_targets = np.asarray(
    all_targets
)

all_predictions = np.asarray(
    all_predictions
)

all_probabilities = np.asarray(
    all_probabilities
)


# =============================================================================
# 20. VERIFY INFERENCE OUTPUTS
# =============================================================================

if len(all_targets) != EXPECTED_TEST_IMAGES:

    raise RuntimeError(
        "\nTARGET COUNT ERROR.\n"
        f"Expected: {EXPECTED_TEST_IMAGES}\n"
        f"Found: {len(all_targets)}"
    )


if len(all_predictions) != EXPECTED_TEST_IMAGES:

    raise RuntimeError(
        "\nPREDICTION COUNT ERROR.\n"
        f"Expected: {EXPECTED_TEST_IMAGES}\n"
        f"Found: {len(all_predictions)}"
    )


if all_probabilities.shape != (
    EXPECTED_TEST_IMAGES,
    NUM_CLASSES
):

    raise RuntimeError(
        "\nPROBABILITY ARRAY SHAPE ERROR.\n"
        f"Expected: "
        f"({EXPECTED_TEST_IMAGES}, {NUM_CLASSES})\n"
        f"Found: {all_probabilities.shape}"
    )


# =============================================================================
# 21. OVERALL CLASSIFICATION METRICS
# =============================================================================

accuracy = accuracy_score(
    all_targets,
    all_predictions
)


precision_macro, recall_macro, f1_macro, _ = (
    precision_recall_fscore_support(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )
)


precision_weighted, recall_weighted, f1_weighted, _ = (
    precision_recall_fscore_support(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0
    )
)


# =============================================================================
# 22. ROC / AUC ANALYSIS
# =============================================================================
#
# Multi-class ROC-AUC is calculated using:
#
#   - one-vs-rest (OVR)
#   - softmax probabilities
#
# Macro AUC:
#   Unweighted mean of the four class-specific AUC values.
#
# Micro AUC:
#   Aggregated contribution across all classes and samples.
#
# =============================================================================

roc_auc_per_class = {}

for class_index, class_name in enumerate(
    CLASS_NAMES
):

    binary_targets = (
        all_targets == class_index
    ).astype(int)

    class_auc = roc_auc_score(
        binary_targets,
        all_probabilities[:, class_index]
    )

    roc_auc_per_class[
        class_name
    ] = float(class_auc)


macro_roc_auc = roc_auc_score(
    all_targets,
    all_probabilities,
    multi_class="ovr",
    average="macro"
)


# -------------------------------------------------------------------------
# Micro ROC-AUC requires one-hot encoded targets.
# -------------------------------------------------------------------------

one_hot_targets = np.zeros(
    (
        len(all_targets),
        NUM_CLASSES
    ),
    dtype=int
)

one_hot_targets[
    np.arange(len(all_targets)),
    all_targets
] = 1


micro_roc_auc = roc_auc_score(
    one_hot_targets,
    all_probabilities,
    average="micro"
)


# =============================================================================
# 23. CONFUSION MATRIX
# =============================================================================

cm = confusion_matrix(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)


# =============================================================================
# 24. CLASSIFICATION REPORT
# =============================================================================

report_dict = classification_report(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
    output_dict=True
)

report_text = classification_report(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)


# =============================================================================
# 25. PER-CLASS METRICS
# =============================================================================

precision, recall, f1, support = (
    precision_recall_fscore_support(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )
)


# =============================================================================
# 26. PRINT RESULTS
# =============================================================================

print("\n")
print("=" * 78)
print("SEED 42 — INDEPENDENT TEST RESULTS")
print("=" * 78)

print(
    f"Test images          : "
    f"{len(test_data)}"
)

print(
    f"Test accuracy        : "
    f"{accuracy * 100:.4f}%"
)

print(
    f"Macro precision      : "
    f"{precision_macro:.6f}"
)

print(
    f"Macro recall         : "
    f"{recall_macro:.6f}"
)

print(
    f"Macro F1             : "
    f"{f1_macro:.6f}"
)

print(
    f"Weighted precision   : "
    f"{precision_weighted:.6f}"
)

print(
    f"Weighted recall      : "
    f"{recall_weighted:.6f}"
)

print(
    f"Weighted F1          : "
    f"{f1_weighted:.6f}"
)


# =============================================================================
# 27. PRINT ROC / AUC
# =============================================================================

print("\n")
print("-" * 78)
print("ROC / AUC METRICS")
print("-" * 78)

for class_name in CLASS_NAMES:

    print(
        f"{class_name:<20}: "
        f"{roc_auc_per_class[class_name]:.6f}"
    )

print(
    f"{'Macro ROC-AUC':<20}: "
    f"{macro_roc_auc:.6f}"
)

print(
    f"{'Micro ROC-AUC':<20}: "
    f"{micro_roc_auc:.6f}"
)


# =============================================================================
# 28. PRINT INFERENCE TIME
# =============================================================================

print("\n")

print(
    f"Total inference time : "
    f"{total_inference_time:.6f} seconds"
)

print(
    f"Average inference    : "
    f"{average_inference_time:.6f} s/image"
)


# =============================================================================
# 29. CLASSIFICATION REPORT
# =============================================================================

print("\n")
print("-" * 78)
print("CLASSIFICATION REPORT")
print("-" * 78)

print(report_text)


# =============================================================================
# 30. CONFUSION MATRIX
# =============================================================================

print("-" * 78)
print("CONFUSION MATRIX")
print("-" * 78)

print(
    "Rows = Actual | Columns = Predicted"
)

print(
    f"{'':>12}"
    + "".join(
        f"{name:>12}"
        for name in CLASS_NAMES
    )
)

for i, row in enumerate(cm):

    print(
        f"{CLASS_NAMES[i]:>12}"
        + "".join(
            f"{value:>12}"
            for value in row
        )
    )


# =============================================================================
# 31. SAVE CONFUSION MATRIX
# =============================================================================

cm_path = os.path.join(
    OUTPUT_DIR,
    "test_confusion_matrix.csv"
)

with open(
    cm_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["Actual / Predicted"]
        + CLASS_NAMES
    )

    for i, row in enumerate(cm):

        writer.writerow(
            [CLASS_NAMES[i]]
            + row.tolist()
        )


# =============================================================================
# 32. SAVE CLASSIFICATION METRICS
# =============================================================================

metrics_path = os.path.join(
    OUTPUT_DIR,
    "test_class_metrics.csv"
)

with open(
    metrics_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Class",
        "Precision",
        "Recall",
        "F1",
        "Support",
        "ROC_AUC"
    ])

    for i, class_name in enumerate(
        CLASS_NAMES
    ):

        writer.writerow([
            class_name,
            f"{precision[i]:.10f}",
            f"{recall[i]:.10f}",
            f"{f1[i]:.10f}",
            int(support[i]),
            f"{roc_auc_per_class[class_name]:.10f}"
        ])


# =============================================================================
# 33. SAVE ROC / AUC SUMMARY
# =============================================================================

auc_path = os.path.join(
    OUTPUT_DIR,
    "roc_auc_results.csv"
)

with open(
    auc_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Metric",
        "Value"
    ])

    for class_name in CLASS_NAMES:

        writer.writerow([
            f"{class_name} ROC-AUC",
            f"{roc_auc_per_class[class_name]:.10f}"
        ])

    writer.writerow([
        "Macro ROC-AUC",
        f"{macro_roc_auc:.10f}"
    ])

    writer.writerow([
        "Micro ROC-AUC",
        f"{micro_roc_auc:.10f}"
    ])


# =============================================================================
# 34. SAVE SOFTMAX PROBABILITIES
# =============================================================================
#
# These probabilities are the underlying scores used for ROC/AUC.
#
# Keeping them provides an additional audit trail without changing
# the independent-test evaluation.
#
# =============================================================================

probabilities_path = os.path.join(
    OUTPUT_DIR,
    "test_softmax_probabilities.csv"
)

with open(
    probabilities_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Index",
        "True_Label",
        "True_Class",
        "Blight_Probability",
        "Healthy_Probability",
        "Rust_Probability",
        "Spot_Probability",
        "Predicted_Label",
        "Predicted_Class"
    ])

    for i in range(
        len(all_targets)
    ):

        true_label = int(
            all_targets[i]
        )

        predicted_label = int(
            all_predictions[i]
        )

        writer.writerow([
            i,
            true_label,
            CLASS_NAMES[true_label],
            f"{all_probabilities[i, 0]:.10f}",
            f"{all_probabilities[i, 1]:.10f}",
            f"{all_probabilities[i, 2]:.10f}",
            f"{all_probabilities[i, 3]:.10f}",
            predicted_label,
            CLASS_NAMES[predicted_label]
        ])


# =============================================================================
# 35. SAVE CLASSIFICATION REPORT
# =============================================================================

report_path = os.path.join(
    OUTPUT_DIR,
    "test_classification_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "MAIZELEAFNET v1.0\n"
    )

    f.write(
        "R4 SEED 42 INDEPENDENT TEST EVALUATION\n"
    )

    f.write(
        "WITH ROC / AUC ANALYSIS\n"
    )

    f.write("=" * 70 + "\n\n")

    f.write(
        f"Seed: {SEED}\n"
    )

    f.write(
        f"Experiment: "
        f"{checkpoint['experiment']}\n"
    )

    f.write(
        f"Checkpoint epoch: "
        f"{checkpoint['epoch']}\n"
    )

    f.write(
        f"Validation accuracy: "
        f"{checkpoint['accuracy']:.4f}%\n"
    )

    f.write(
        f"Validation loss: "
        f"{checkpoint['loss']:.6f}\n"
    )

    f.write(
        f"Independent test images: "
        f"{len(test_data)}\n\n"
    )

    f.write(
        "CLASSIFICATION REPORT\n"
    )

    f.write("-" * 70 + "\n")

    f.write(
        report_text
    )

    f.write(
        "\n\nROC / AUC METRICS\n"
    )

    f.write("-" * 70 + "\n")

    for class_name in CLASS_NAMES:

        f.write(
            f"{class_name}: "
            f"{roc_auc_per_class[class_name]:.10f}\n"
        )

    f.write(
        f"Macro ROC-AUC: "
        f"{macro_roc_auc:.10f}\n"
    )

    f.write(
        f"Micro ROC-AUC: "
        f"{micro_roc_auc:.10f}\n"
    )

    f.write(
        "\n\nCONFUSION MATRIX\n"
    )

    f.write(
        "Rows = Actual | Columns = Predicted\n\n"
    )

    f.write(
        ",".join(
            ["Actual / Predicted"]
            + CLASS_NAMES
        )
        + "\n"
    )

    for i, row in enumerate(cm):

        f.write(
            ",".join(
                [CLASS_NAMES[i]]
                + [str(x) for x in row]
            )
            + "\n"
        )


# =============================================================================
# 36. MACHINE-READABLE RESULTS
# =============================================================================

results = {

    "model":
        "MaizeLeafNet v1.0",

    "experiment":
        "R4 multi-seed independent test",

    "seed":
        int(SEED),

    "checkpoint":
        CHECKPOINT_PATH,

    "checkpoint_epoch":
        int(checkpoint["epoch"]),

    "validation_accuracy_percent":
        float(checkpoint["accuracy"]),

    "validation_loss":
        float(checkpoint["loss"]),

    "test_images":
        int(len(test_data)),

    "test_accuracy":
        float(accuracy),

    "test_accuracy_percent":
        float(accuracy * 100),

    "macro_precision":
        float(precision_macro),

    "macro_recall":
        float(recall_macro),

    "macro_f1":
        float(f1_macro),

    "weighted_precision":
        float(precision_weighted),

    "weighted_recall":
        float(recall_weighted),

    "weighted_f1":
        float(f1_weighted),

    "roc_auc_method":
        "one-vs-rest",

    "roc_auc_score_source":
        "softmax probabilities",

    "roc_auc_per_class":
        roc_auc_per_class,

    "macro_roc_auc":
        float(macro_roc_auc),

    "micro_roc_auc":
        float(micro_roc_auc),

    "parameters":
        int(total_params),

    "trainable_parameters":
        int(trainable_params),

    "average_inference_time_seconds":
        float(average_inference_time),

    "total_inference_time_seconds":
        float(total_inference_time),

    "test_set_used_during_training":
        False,

    "class_names":
        CLASS_NAMES,

    "class_to_index":
        test_data.class_to_idx,

    "classification_report":
        report_dict,

    "confusion_matrix":
        cm.tolist()
}


results_path = os.path.join(
    OUTPUT_DIR,
    "independent_test_results_auc.json"
)

with open(
    results_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# =============================================================================
# 37. FINAL MESSAGE
# =============================================================================

print("\n")
print("=" * 78)
print("SEED 42 INDEPENDENT TEST EVALUATION COMPLETE")
print("=" * 78)

print(
    f"Frozen checkpoint       : Epoch "
    f"{checkpoint['epoch']}"
)

print(
    f"Validation accuracy     : "
    f"{checkpoint['accuracy']:.4f}%"
)

print(
    f"Independent test images : "
    f"{len(test_data)}"
)

print(
    f"Independent test acc.   : "
    f"{accuracy * 100:.4f}%"
)

print(
    f"Macro precision         : "
    f"{precision_macro:.6f}"
)

print(
    f"Macro recall            : "
    f"{recall_macro:.6f}"
)

print(
    f"Macro F1                : "
    f"{f1_macro:.6f}"
)

print(
    f"Macro ROC-AUC           : "
    f"{macro_roc_auc:.6f}"
)

print(
    f"Micro ROC-AUC           : "
    f"{micro_roc_auc:.6f}"
)

print(
    f"Average inference       : "
    f"{average_inference_time:.6f} s/image"
)

print("\nSaved results:")

print(
    f"  {cm_path}"
)

print(
    f"  {metrics_path}"
)

print(
    f"  {auc_path}"
)

print(
    f"  {probabilities_path}"
)

print(
    f"  {report_path}"
)

print(
    f"  {results_path}"
)

print("\nIMPORTANT:")

print(
    "The independent TEST dataset was used ONLY "
    "for final evaluation."
)

print(
    "No training, checkpoint selection, or "
    "hyperparameter tuning was performed on the test set."
)

print(
    "ROC/AUC was calculated from the model's "
    "softmax probabilities using one-vs-rest classification."
)

print("=" * 78)