# =============================================================================
# MAIZELEAFNET v1.0
# R4 MULTI-SEED INDEPENDENT TEST EVALUATION
# WITH ROC / AUC ANALYSIS
# =============================================================================
#
# Purpose:
#   Evaluate the frozen best checkpoints from the R4 multi-seed experiment:
#
#       Seed 123
#       Seed 2026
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
# Additional R4 evaluation:
#   - One-vs-rest ROC curves
#   - Per-class ROC-AUC
#   - Macro ROC-AUC
#   - Micro ROC-AUC
#
# The test protocol remains matched to the authoritative seed-42
# independent-test evaluation:
#
#   Input size: 224 x 224
#   Resize: (224, 224)
#   Normalization:
#       mean = [0.485, 0.456, 0.406]
#       std  = [0.229, 0.224, 0.225]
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
    roc_curve,
    roc_auc_score
)

import matplotlib.pyplot as plt


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

NUM_CLASSES = 4

CLASS_NAMES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot"
]

BATCH_SIZE = 32

DEVICE = torch.device("cpu")

# R4 seeds to evaluate
SEEDS = [
    123,
    2026
]


# =============================================================================
# 2. PATHS
# =============================================================================

PROJECT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# -------------------------------------------------------------------------
# IMPORTANT:
# This assumes this script is placed in:
#
#     revision_2026/04_multiseed/
#
# and that the dataset directory remains at project root:
#
#     dataset/test
# -------------------------------------------------------------------------

TEST_DIR = os.path.abspath(
    os.path.join(
        PROJECT_DIR,
        "..",
        "..",
        "dataset",
        "test"
    )
)

RESULTS_DIR = os.path.join(
    PROJECT_DIR,
    "results"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "independent_test"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================================
# 3. CHECKPOINT PATHS
# =============================================================================

CHECKPOINT_PATHS = {

    123: os.path.join(
        RESULTS_DIR,
        "best_model_seed_123.pth"
    ),

    2026: os.path.join(
        RESULTS_DIR,
        "best_model_seed_2026.pth"
    )
}


# =============================================================================
# 4. REPRODUCIBILITY
# =============================================================================

torch.manual_seed(42)
np.random.seed(42)


# =============================================================================
# 5. EXACT MODEL ARCHITECTURE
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
# 6. HEADER
# =============================================================================

print("=" * 78)
print("MAIZELEAFNET v1.0")
print("R4 MULTI-SEED INDEPENDENT TEST EVALUATION")
print("WITH ROC / AUC ANALYSIS")
print("=" * 78)

print(f"Device           : {DEVICE}")
print(f"Test directory   : {TEST_DIR}")
print(f"Output directory : {OUTPUT_DIR}")


# =============================================================================
# 7. VERIFY TEST DIRECTORY
# =============================================================================

if not os.path.isdir(TEST_DIR):

    raise FileNotFoundError(
        f"\nTEST DIRECTORY NOT FOUND:\n{TEST_DIR}"
    )


# =============================================================================
# 8. VERIFY CHECKPOINTS
# =============================================================================

for seed in SEEDS:

    checkpoint_path = CHECKPOINT_PATHS[seed]

    if not os.path.isfile(checkpoint_path):

        raise FileNotFoundError(
            f"\nCHECKPOINT NOT FOUND FOR SEED {seed}:\n"
            f"{checkpoint_path}"
        )


# =============================================================================
# 9. EXACT TEST PREPROCESSING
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
# 10. LOAD TEST DATASET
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
# 11. VERIFY TEST IMAGE COUNT
# =============================================================================

EXPECTED_TEST_IMAGES = 630

if len(test_data) != EXPECTED_TEST_IMAGES:

    raise RuntimeError(
        "\nTEST DATASET SIZE ERROR.\n"
        f"Expected: {EXPECTED_TEST_IMAGES}\n"
        f"Found: {len(test_data)}\n\n"
        "DO NOT CONTINUE."
    )


# =============================================================================
# 12. VERIFY CLASS MAPPING
# =============================================================================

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
# 13. TEST DATALOADER
# =============================================================================

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)


# =============================================================================
# 14. FUNCTION TO EXTRACT MODEL STATE DICT
# =============================================================================

def load_model_checkpoint(
    model,
    checkpoint_path
):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint[
                "model_state_dict"
            ]

            checkpoint_type = "full_checkpoint"

        else:

            state_dict = checkpoint

            checkpoint_type = "state_dict"

    else:

        raise RuntimeError(
            "\nUNRECOGNIZED CHECKPOINT FORMAT:\n"
            f"{checkpoint_path}"
        )

    if not isinstance(
        state_dict,
        dict
    ):

        raise RuntimeError(
            "\nINVALID MODEL STATE DICTIONARY:\n"
            f"{checkpoint_path}"
        )

    model.load_state_dict(
        state_dict
    )

    return checkpoint_type


# =============================================================================
# 15. ROC / AUC CALCULATION FUNCTION
# =============================================================================

def calculate_roc_auc_metrics(
    targets,
    probabilities
):

    # -------------------------------------------------------------------------
    # Verify probability matrix
    # -------------------------------------------------------------------------

    expected_shape = (
        len(targets),
        NUM_CLASSES
    )

    if probabilities.shape != expected_shape:

        raise RuntimeError(
            "\nPROBABILITY ARRAY SHAPE ERROR.\n"
            f"Expected: {expected_shape}\n"
            f"Found: {probabilities.shape}"
        )

    # -------------------------------------------------------------------------
    # Verify probability values
    # -------------------------------------------------------------------------

    if not np.all(
        np.isfinite(probabilities)
    ):

        raise RuntimeError(
            "\nINVALID PROBABILITIES DETECTED.\n"
            "Probability array contains NaN or infinite values."
        )

    # -------------------------------------------------------------------------
    # Verify each probability row approximately sums to 1
    # -------------------------------------------------------------------------

    probability_sums = probabilities.sum(
        axis=1
    )

    if not np.allclose(
        probability_sums,
        1.0,
        atol=1e-5
    ):

        raise RuntimeError(
            "\nPROBABILITY NORMALIZATION ERROR.\n"
            "Softmax probabilities do not sum to approximately 1."
        )

    # -------------------------------------------------------------------------
    # One-hot encode targets
    # -------------------------------------------------------------------------

    y_true_one_hot = np.zeros(
        (
            len(targets),
            NUM_CLASSES
        ),
        dtype=int
    )

    y_true_one_hot[
        np.arange(len(targets)),
        targets
    ] = 1

    # -------------------------------------------------------------------------
    # Store ROC data
    # -------------------------------------------------------------------------

    roc_data = {}

    per_class_auc = {}

    # -------------------------------------------------------------------------
    # Calculate one-vs-rest ROC/AUC for every class
    # -------------------------------------------------------------------------

    for class_index, class_name in enumerate(
        CLASS_NAMES
    ):

        y_true_class = y_true_one_hot[
            :,
            class_index
        ]

        y_score_class = probabilities[
            :,
            class_index
        ]

        # Each class must contain both positive and negative examples
        if len(np.unique(y_true_class)) != 2:

            raise RuntimeError(
                "\nROC/AUC CALCULATION ERROR.\n"
                f"Class '{class_name}' does not contain both "
                "positive and negative examples."
            )

        fpr, tpr, thresholds = roc_curve(
            y_true_class,
            y_score_class
        )

        auc_value = roc_auc_score(
            y_true_class,
            y_score_class
        )

        roc_data[class_name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist()
        }

        per_class_auc[class_name] = float(
            auc_value
        )

    # -------------------------------------------------------------------------
    # Macro ROC-AUC
    # -------------------------------------------------------------------------

    macro_auc = roc_auc_score(
        y_true_one_hot,
        probabilities,
        average="macro",
        multi_class="ovr"
    )

    # -------------------------------------------------------------------------
    # Micro ROC-AUC
    # -------------------------------------------------------------------------

    micro_auc = roc_auc_score(
        y_true_one_hot,
        probabilities,
        average="micro"
    )

    return (
        roc_data,
        per_class_auc,
        float(macro_auc),
        float(micro_auc)
    )


# =============================================================================
# 16. ROC CURVE PLOT FUNCTION
# =============================================================================

def save_roc_curve_plot(
    roc_data,
    per_class_auc,
    macro_auc,
    micro_auc,
    output_path,
    seed
):

    plt.figure(
        figsize=(8, 7)
    )

    # -------------------------------------------------------------------------
    # Plot each class
    # -------------------------------------------------------------------------

    for class_name in CLASS_NAMES:

        plt.plot(
            roc_data[class_name]["fpr"],
            roc_data[class_name]["tpr"],
            label=(
                f"{class_name} "
                f"(AUC = {per_class_auc[class_name]:.4f})"
            )
        )

    # -------------------------------------------------------------------------
    # Chance line
    # -------------------------------------------------------------------------

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Chance"
    )

    # -------------------------------------------------------------------------
    # Labels and title
    # -------------------------------------------------------------------------

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        f"MaizeLeafNet v1.0 — Seed {seed}\n"
        f"ROC Curves (Macro AUC = {macro_auc:.4f}, "
        f"Micro AUC = {micro_auc:.4f})"
    )

    plt.legend(
        loc="lower right"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =============================================================================
# 17. FUNCTION FOR ONE SEED
# =============================================================================

def evaluate_seed(seed):

    checkpoint_path = CHECKPOINT_PATHS[
        seed
    ]

    print("\n")
    print("=" * 78)
    print(f"EVALUATING SEED {seed}")
    print("=" * 78)

    print(
        f"Checkpoint: {checkpoint_path}"
    )

    # -------------------------------------------------------------------------
    # Create fresh model
    # -------------------------------------------------------------------------

    model = PlantCNN(
        num_classes=NUM_CLASSES
    )

    model.to(DEVICE)

    # -------------------------------------------------------------------------
    # Load frozen checkpoint
    # -------------------------------------------------------------------------

    checkpoint_type = load_model_checkpoint(
        model,
        checkpoint_path
    )

    print(
        f"Checkpoint format : {checkpoint_type}"
    )

    # -------------------------------------------------------------------------
    # Verify parameter count
    # -------------------------------------------------------------------------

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
        f"Parameters        : {total_params:,}"
    )

    print(
        f"Trainable params  : {trainable_params:,}"
    )

    if total_params != 1_255_716:

        raise RuntimeError(
            "\nMODEL PARAMETER COUNT MISMATCH.\n"
            f"Expected: 1,255,716\n"
            f"Found: {total_params:,}"
        )

    # -------------------------------------------------------------------------
    # Frozen evaluation mode
    # -------------------------------------------------------------------------

    model.eval()

    all_targets = []
    all_predictions = []
    all_probabilities = []

    # -------------------------------------------------------------------------
    # Independent test inference
    # -------------------------------------------------------------------------

    inference_start = time.time()

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(
                images
            )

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

    # -------------------------------------------------------------------------
    # Convert arrays
    # -------------------------------------------------------------------------

    all_targets = np.asarray(
        all_targets
    )

    all_predictions = np.asarray(
        all_predictions
    )

    all_probabilities = np.asarray(
        all_probabilities
    )

    # -------------------------------------------------------------------------
    # Verify exactly 630 predictions
    # -------------------------------------------------------------------------

    if len(all_predictions) != 630:

        raise RuntimeError(
            "\nPREDICTION COUNT ERROR.\n"
            f"Expected: 630\n"
            f"Found: {len(all_predictions)}"
        )

    # -------------------------------------------------------------------------
    # Verify probability matrix
    # -------------------------------------------------------------------------

    if all_probabilities.shape != (
        630,
        NUM_CLASSES
    ):

        raise RuntimeError(
            "\nPROBABILITY MATRIX ERROR.\n"
            f"Expected shape: (630, {NUM_CLASSES})\n"
            f"Found: {all_probabilities.shape}"
        )

    # =========================================================================
    # OVERALL CLASSIFICATION METRICS
    # =========================================================================

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    (
        precision_macro,
        recall_macro,
        f1_macro,
        _
    ) = precision_recall_fscore_support(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    (
        precision_weighted,
        recall_weighted,
        f1_weighted,
        _
    ) = precision_recall_fscore_support(
        all_targets,
        all_predictions,
        average="weighted",
        zero_division=0
    )

    # =========================================================================
    # CONFUSION MATRIX
    # =========================================================================

    cm = confusion_matrix(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    # =========================================================================
    # CLASSIFICATION REPORT
    # =========================================================================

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

    # =========================================================================
    # PER-CLASS METRICS
    # =========================================================================

    (
        precision,
        recall,
        f1,
        support
    ) = precision_recall_fscore_support(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )

    # =========================================================================
    # ROC / AUC
    # =========================================================================

    (
        roc_data,
        per_class_auc,
        macro_auc,
        micro_auc
    ) = calculate_roc_auc_metrics(
        all_targets,
        all_probabilities
    )

    # =========================================================================
    # PRINT RESULTS
    # =========================================================================

    print("\n")
    print("-" * 78)
    print(f"SEED {seed} — INDEPENDENT TEST RESULTS")
    print("-" * 78)

    print(
        f"Test images          : {len(test_data)}"
    )

    print(
        f"Test accuracy        : "
        f"{accuracy * 100:.4f}%"
    )

    print(
        f"Macro precision      : "
        f"{precision_macro:.4f}"
    )

    print(
        f"Macro recall         : "
        f"{recall_macro:.4f}"
    )

    print(
        f"Macro F1             : "
        f"{f1_macro:.4f}"
    )

    print(
        f"Weighted precision   : "
        f"{precision_weighted:.4f}"
    )

    print(
        f"Weighted recall      : "
        f"{recall_weighted:.4f}"
    )

    print(
        f"Weighted F1          : "
        f"{f1_weighted:.4f}"
    )

    print("\nROC / AUC METRICS")
    print("-" * 78)

    for class_name in CLASS_NAMES:

        print(
            f"{class_name:<20}: "
            f"{per_class_auc[class_name]:.6f}"
        )

    print(
        f"{'Macro ROC-AUC':<20}: "
        f"{macro_auc:.6f}"
    )

    print(
        f"{'Micro ROC-AUC':<20}: "
        f"{micro_auc:.6f}"
    )

    print(
        f"\nAverage inference    : "
        f"{average_inference_time:.6f} s/image"
    )

    print("\n")
    print("CLASSIFICATION REPORT")
    print("-" * 78)

    print(report_text)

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

    # =========================================================================
    # CREATE SEED-SPECIFIC OUTPUT DIRECTORY
    # =========================================================================

    seed_output_dir = os.path.join(
        OUTPUT_DIR,
        f"seed_{seed}"
    )

    os.makedirs(
        seed_output_dir,
        exist_ok=True
    )

    # =========================================================================
    # SAVE CONFUSION MATRIX
    # =========================================================================

    cm_path = os.path.join(
        seed_output_dir,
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

    # =========================================================================
    # SAVE PER-CLASS CLASSIFICATION METRICS
    # =========================================================================

    metrics_path = os.path.join(
        seed_output_dir,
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
            "Support"
        ])

        for i, class_name in enumerate(
            CLASS_NAMES
        ):

            writer.writerow([
                class_name,
                f"{precision[i]:.6f}",
                f"{recall[i]:.6f}",
                f"{f1[i]:.6f}",
                int(support[i])
            ])

    # =========================================================================
    # SAVE ROC / AUC SUMMARY
    # =========================================================================

    auc_path = os.path.join(
        seed_output_dir,
        "test_roc_auc.csv"
    )

    with open(
        auc_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Class",
            "ROC_AUC"
        ])

        for class_name in CLASS_NAMES:

            writer.writerow([
                class_name,
                f"{per_class_auc[class_name]:.10f}"
            ])

        writer.writerow([
            "Macro ROC-AUC",
            f"{macro_auc:.10f}"
        ])

        writer.writerow([
            "Micro ROC-AUC",
            f"{micro_auc:.10f}"
        ])

    # =========================================================================
    # SAVE ROC CURVE DATA
    # =========================================================================

    roc_data_path = os.path.join(
        seed_output_dir,
        "test_roc_curve_data.csv"
    )

    with open(
        roc_data_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Class",
            "FPR",
            "TPR",
            "Threshold"
        ])

        for class_name in CLASS_NAMES:

            class_data = roc_data[
                class_name
            ]

            for fpr_value, tpr_value, threshold in zip(
                class_data["fpr"],
                class_data["tpr"],
                class_data["thresholds"]
            ):

                writer.writerow([
                    class_name,
                    f"{fpr_value:.10f}",
                    f"{tpr_value:.10f}",
                    f"{threshold:.10f}"
                    if np.isfinite(threshold)
                    else "inf"
                ])

    # =========================================================================
    # SAVE ROC CURVE FIGURE
    # =========================================================================

    roc_plot_path = os.path.join(
        seed_output_dir,
        "test_roc_curves.png"
    )

    save_roc_curve_plot(
        roc_data=roc_data,
        per_class_auc=per_class_auc,
        macro_auc=macro_auc,
        micro_auc=micro_auc,
        output_path=roc_plot_path,
        seed=seed
    )

    # =========================================================================
    # SAVE CLASSIFICATION REPORT
    # =========================================================================

    report_path = os.path.join(
        seed_output_dir,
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
            "R4 MULTI-SEED INDEPENDENT TEST\n"
        )

        f.write("=" * 70 + "\n\n")

        f.write(
            f"Seed: {seed}\n"
        )

        f.write(
            f"Checkpoint: "
            f"{checkpoint_path}\n"
        )

        f.write(
            f"Checkpoint format: "
            f"{checkpoint_type}\n"
        )

        f.write(
            f"Independent test images: "
            f"{len(test_data)}\n\n"
        )

        f.write(
            "CLASSIFICATION REPORT\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        f.write(
            report_text
        )

        f.write(
            "\n\nROC / AUC METRICS\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        for class_name in CLASS_NAMES:

            f.write(
                f"{class_name}: "
                f"{per_class_auc[class_name]:.10f}\n"
            )

        f.write(
            f"Macro ROC-AUC: "
            f"{macro_auc:.10f}\n"
        )

        f.write(
            f"Micro ROC-AUC: "
            f"{micro_auc:.10f}\n"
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

    # =========================================================================
    # MACHINE-READABLE RESULTS
    # =========================================================================

    results = {

        "model":
            "MaizeLeafNet v1.0",

        "experiment":
            "R4 multi-seed independent test",

        "seed":
            int(seed),

        "checkpoint":
            checkpoint_path,

        "checkpoint_format":
            checkpoint_type,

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

        "roc_auc": {

            "Blight":
                float(per_class_auc["Blight"]),

            "Healthy":
                float(per_class_auc["Healthy"]),

            "Rust":
                float(per_class_auc["Rust"]),

            "Spot":
                float(per_class_auc["Spot"]),

            "macro":
                float(macro_auc),

            "micro":
                float(micro_auc)
        },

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
            cm.tolist(),

        "roc_curve_data":
            roc_data
    }

    results_path = os.path.join(
        seed_output_dir,
        "independent_test_results.json"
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

    # =========================================================================
    # RETURN RESULTS
    # =========================================================================

    return results


# =============================================================================
# 18. RUN BOTH SEEDS
# =============================================================================

all_results = {}

for seed in SEEDS:

    all_results[str(seed)] = evaluate_seed(
        seed
    )


# =============================================================================
# 19. SAVE COMBINED R4 RESULTS
# =============================================================================

combined_path = os.path.join(
    OUTPUT_DIR,
    "r4_two_seed_independent_test_results.json"
)

with open(
    combined_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        all_results,
        f,
        indent=4
    )


# =============================================================================
# 20. FINAL COMPARISON
# =============================================================================

print("\n")
print("=" * 78)
print("R4 TWO-SEED INDEPENDENT TEST SUMMARY")
print("=" * 78)

print(
    f"{'Seed':<12}"
    f"{'Accuracy':<15}"
    f"{'Macro F1':<15}"
    f"{'Macro Recall':<15}"
    f"{'Macro AUC':<15}"
)

print("-" * 72)

for seed in SEEDS:

    result = all_results[str(seed)]

    print(
        f"{seed:<12}"
        f"{result['test_accuracy_percent']:<15.4f}"
        f"{result['macro_f1']:<15.4f}"
        f"{result['macro_recall']:<15.4f}"
        f"{result['roc_auc']['macro']:<15.6f}"
    )


print("\n")
print("Saved combined results:")
print(
    f"  {combined_path}"
)

print("\nIMPORTANT:")
print(
    "Both checkpoints were evaluated as frozen models."
)

print(
    "No training, checkpoint selection, hyperparameter "
    "tuning, or test-set modification was performed."
)

print(
    "The independent TEST dataset was used only for "
    "final evaluation."
)

print(
    "ROC/AUC was calculated from the model's softmax "
    "probabilities using one-vs-rest classification."
)

print("=" * 78)