"""
R3 — ReLU Activation Ablation
MaizeLeafNet Reviewer Revision

Purpose:
    Compare a ReLU-based version of PlantCNN against the
    authoritative SiLU-based architecture.

IMPORTANT:
    - This script does NOT modify models/plant_cnnv2.py.
    - This script does NOT modify the authoritative checkpoint.
    - The independent test set is NOT used.
    - Only the activation function is changed.
    - Training uses the same controlled protocol as the
      authoritative train4v2_rerun_2026_08 experiment.
"""

from pathlib import Path
import sys
import json
import random
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

R3_ROOT = (
    PROJECT_ROOT
    / "revision_2026"
    / "03_architecture_ablation"
)

OUTPUT_DIR = (
    R3_ROOT
    / "results"
)

CHECKPOINT_PATH = (
    OUTPUT_DIR
    / "best_model_relu.pth"
)

HISTORY_PATH = (
    OUTPUT_DIR
    / "training_history_relu.json"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "relu_ablation_summary.json"
)


# ============================================================
# PYTHON IMPORT PATH
# ============================================================

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )

if str(R3_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(R3_ROOT)
    )


from models.plant_cnn_relu import PlantCNNReLU


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

SEED = 42

DEVICE = torch.device("cpu")

NUM_CLASSES = 4

IMAGE_SIZE = 224

BATCH_SIZE = 32

MAX_EPOCHS = 50

EARLY_STOPPING_PATIENCE = 10

LEARNING_RATE = 0.001

WEIGHT_DECAY = 1e-4

LABEL_SMOOTHING = 0.1

SCHEDULER_FACTOR = 0.5

SCHEDULER_PATIENCE = 3

MIN_LR = 1e-5


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)

random.seed(SEED)

np.random.seed(SEED)

torch.backends.cudnn.benchmark = False

torch.backends.cudnn.deterministic = True


# ============================================================
# DATASET PATHS
# ============================================================

TRAIN_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "train"
)

VAL_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "val"
)


# ============================================================
# DATA TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.8, 1.0)
    ),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(
        15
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


val_transform = transforms.Compose([

    transforms.Resize(
        (
            IMAGE_SIZE,
            IMAGE_SIZE
        )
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


# ============================================================
# DATASETS
# ============================================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


# ============================================================
# DATA LOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# MODEL
# ============================================================

model = PlantCNNReLU(
    num_classes=NUM_CLASSES
)

model.to(DEVICE)


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    label_smoothing=LABEL_SMOOTHING
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# LEARNING-RATE SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=SCHEDULER_FACTOR,
    patience=SCHEDULER_PATIENCE,
    min_lr=MIN_LR
)


# ============================================================
# PARAMETER COUNT
# ============================================================

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate():

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = (
                outputs.argmax(
                    dim=1
                )
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = (
        running_loss
        / total
    )

    accuracy = (
        correct
        / total
    )

    return (
        average_loss,
        accuracy
    )


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    print("=" * 70)
    print("R3 — RELU ACTIVATION ABLATION")
    print("MaizeLeafNet Reviewer Revision")
    print("=" * 70)

    print("\nIMPORTANT:")
    print("  Independent test set will NOT be used.")
    print("  Authoritative model will NOT be modified.")
    print("  Authoritative checkpoint will NOT be modified.")
    print("  Dataset files will NOT be modified.")

    print("\nTRAINING CONFIGURATION")

    print(
        f"  Seed: {SEED}"
    )

    print(
        f"  Device: {DEVICE}"
    )

    print(
        f"  Training images: "
        f"{len(train_dataset)}"
    )

    print(
        f"  Validation images: "
        f"{len(val_dataset)}"
    )

    print(
        f"  Batch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"  Maximum epochs: "
        f"{MAX_EPOCHS}"
    )

    print(
        f"  Early stopping patience: "
        f"{EARLY_STOPPING_PATIENCE}"
    )

    print(
        f"  Initial learning rate: "
        f"{LEARNING_RATE}"
    )

    print(
        f"  Weight decay: "
        f"{WEIGHT_DECAY}"
    )

    print(
        f"  Label smoothing: "
        f"{LABEL_SMOOTHING}"
    )

    print(
        f"  Scheduler: "
        f"ReduceLROnPlateau"
    )

    print(
        f"  Scheduler factor: "
        f"{SCHEDULER_FACTOR}"
    )

    print(
        f"  Scheduler patience: "
        f"{SCHEDULER_PATIENCE}"
    )

    print(
        f"  Minimum learning rate: "
        f"{MIN_LR}"
    )

    print(
        f"\nMODEL PARAMETERS"
    )

    print(
        f"  Total: "
        f"{total_parameters:,}"
    )

    print(
        f"  Trainable: "
        f"{trainable_parameters:,}"
    )

    # --------------------------------------------------------
    # Best-model tracking
    # --------------------------------------------------------

    best_accuracy = -1.0

    best_loss = float("inf")

    best_epoch = 0

    best_state = None

    epochs_without_improvement = 0

    history = []

    total_training_start = time.perf_counter()

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.perf_counter()

        model.train()

        running_loss = 0.0

        correct = 0

        total = 0

        # ----------------------------------------------------
        # Training batches
        # ----------------------------------------------------

        for images, labels in train_loader:

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            optimizer.zero_grad()

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = (
                outputs.argmax(
                    dim=1
                )
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        # ----------------------------------------------------
        # Training metrics
        # ----------------------------------------------------

        train_loss = (
            running_loss
            / total
        )

        train_accuracy = (
            correct
            / total
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_loss, val_accuracy = (
            evaluate()
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step(
            val_accuracy
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # ----------------------------------------------------
        # Epoch timing
        # ----------------------------------------------------

        epoch_time_seconds = (
            time.perf_counter()
            - epoch_start
        )

        # ----------------------------------------------------
        # Record epoch
        # ----------------------------------------------------

        epoch_record = {

            "epoch":
                int(epoch),

            "epoch_time_seconds":
                float(
                    epoch_time_seconds
                ),

            "train_loss":
                float(
                    train_loss
                ),

            "train_accuracy":
                float(
                    train_accuracy
                ),

            "val_loss":
                float(
                    val_loss
                ),

            "val_accuracy":
                float(
                    val_accuracy
                ),

            "learning_rate":
                float(
                    current_lr
                )
        }

        history.append(
            epoch_record
        )

        # ----------------------------------------------------
        # Console output
        # ----------------------------------------------------

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Time: {epoch_time_seconds:.2f}s | "
            f"Train Loss: {train_loss:.6f} | "
            f"Train Acc: {train_accuracy * 100:.4f}% | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val Acc: {val_accuracy * 100:.4f}% | "
            f"LR: {current_lr:.7f}"
        )

        # ----------------------------------------------------
        # Checkpoint selection
        #
        # Primary criterion:
        #     validation accuracy
        #
        # Tie-breaker:
        #     validation loss
        # ----------------------------------------------------

        improved = False

        if val_accuracy > best_accuracy:

            improved = True

        elif (
            val_accuracy == best_accuracy
            and val_loss < best_loss
        ):

            improved = True

        if improved:

            best_accuracy = (
                val_accuracy
            )

            best_loss = (
                val_loss
            )

            best_epoch = (
                epoch
            )

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

            print(
                "  -> New best checkpoint"
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                "\nEarly stopping triggered."
            )

            break

    # --------------------------------------------------------
    # Total training time
    # --------------------------------------------------------

    total_training_time_seconds = (
        time.perf_counter()
        - total_training_start
    )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if best_state is None:

        raise RuntimeError(
            "No best model checkpoint was recorded."
        )

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    torch.save(
        best_state,
        CHECKPOINT_PATH
    )

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    with HISTORY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Calculate timing statistics
    # --------------------------------------------------------

    epoch_times = [
        record[
            "epoch_time_seconds"
        ]
        for record in history
    ]

    average_epoch_time = (
        sum(epoch_times)
        / len(epoch_times)
    )

    # --------------------------------------------------------
    # Create summary
    # --------------------------------------------------------

    summary = {

        "experiment":
            "R3_relu_activation_ablation",

        "date":
            "2026-08-25",

        "comparison_baseline":
            "train4v2_rerun_2026_08",

        "baseline_activation":
            "SiLU",

        "ablation_activation":
            "ReLU",

        "seed":
            SEED,

        "device":
            str(DEVICE),

        "training_images":
            int(
                len(train_dataset)
            ),

        "validation_images":
            int(
                len(val_dataset)
            ),

        "test_images_used":
            0,

        "input_size":
            "224x224",

        "batch_size":
            BATCH_SIZE,

        "max_epochs":
            MAX_EPOCHS,

        "epochs_completed":
            len(history),

        "early_stopping_patience":
            EARLY_STOPPING_PATIENCE,

        "initial_learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "label_smoothing":
            LABEL_SMOOTHING,

        "scheduler":
            "ReduceLROnPlateau",

        "scheduler_mode":
            "max",

        "scheduler_factor":
            SCHEDULER_FACTOR,

        "scheduler_patience":
            SCHEDULER_PATIENCE,

        "minimum_learning_rate":
            MIN_LR,

        "total_parameters":
            int(
                total_parameters
            ),

        "trainable_parameters":
            int(
                trainable_parameters
            ),

        "best_epoch":
            int(
                best_epoch
            ),

        "best_validation_accuracy":
            float(
                best_accuracy
            ),

        "best_validation_loss":
            float(
                best_loss
            ),

        "average_epoch_time_seconds":
            float(
                average_epoch_time
            ),

        "total_training_time_seconds":
            float(
                total_training_time_seconds
            ),

        "checkpoint":
            str(
                CHECKPOINT_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),

        "training_history":
            str(
                HISTORY_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),

        "test_evaluation_performed":
            False,

        "authoritative_model_modified":
            False,

        "authoritative_checkpoint_modified":
            False,

        "dataset_modified":
            False
    }

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("R3 RELU ABLATION COMPLETE")
    print("=" * 70)

    print(
        f"\nBest epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_accuracy * 100:.4f}%"
    )

    print(
        f"Best validation loss: "
        f"{best_loss:.6f}"
    )

    print(
        f"\nEpochs completed: "
        f"{len(history)}"
    )

    print(
        f"Average epoch time: "
        f"{average_epoch_time:.2f} seconds"
    )

    print(
        f"Total training time: "
        f"{total_training_time_seconds:.2f} seconds"
    )

    print(
        f"\nReLU parameters: "
        f"{total_parameters:,}"
    )

    print(
        "\nIndependent test evaluation: "
        "NOT PERFORMED"
    )

    print("\nSaved files:")

    print(
        f"  {CHECKPOINT_PATH.relative_to(PROJECT_ROOT)}"
    )

    print(
        f"  {HISTORY_PATH.relative_to(PROJECT_ROOT)}"
    )

    print(
        f"  {SUMMARY_PATH.relative_to(PROJECT_ROOT)}"
    )

    print(
        "\nAuthoritative experiment modified: NO"
    )

    print(
        "Dataset modified: NO"
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()