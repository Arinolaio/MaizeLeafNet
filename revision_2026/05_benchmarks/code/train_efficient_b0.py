"""
R5 — EfficientNet-B0 Benchmark Training
=======================================

Purpose:
    Train ImageNet-pretrained EfficientNet-B0 as an external
    lightweight CNN benchmark for MaizeLeafNet.

IMPORTANT:
    - Seed 42 only.
    - CPU training.
    - Independent test set is NEVER accessed.
    - Training uses dataset/train only.
    - Validation uses dataset/val only.
    - Training can pause and continue safely.
    - Each execution is limited to approximately 2 hours.
    - The best checkpoint is selected using validation accuracy.
    - The independent test set will be evaluated separately.

R5 benchmark:
    Model: EfficientNet-B0
    Pretraining: ImageNet-1K
    Input: 224 x 224
    Batch size: 32
    Maximum epochs: 50
    Early stopping patience: 10
    Optimizer: AdamW
    Initial LR: 0.0001
    Weight decay: 1e-4
    Loss: CrossEntropyLoss(label_smoothing=0.1)
    Scheduler: ReduceLROnPlateau
    Seed: 42
    Device: CPU
"""

from pathlib import Path
import csv
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# ================================================================
# 1. EXPERIMENT CONFIGURATION
# ================================================================

EXPERIMENT_NAME = "r5_efficientnet_b0"

MODEL_NAME = "EfficientNet-B0"

SEED = 42

BATCH_SIZE = 32

MAX_EPOCHS = 50

EARLY_STOPPING_PATIENCE = 10

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 1e-4

LABEL_SMOOTHING = 0.1

SCHEDULER_FACTOR = 0.5

SCHEDULER_PATIENCE = 3

MIN_LR = 1e-5

MAX_RUNTIME_HOURS = 2.0

MAX_RUNTIME_SECONDS = MAX_RUNTIME_HOURS * 3600

NUM_WORKERS = 0

DEVICE = torch.device("cpu")

EXPECTED_TRAIN_SIZE = 2927

EXPECTED_VAL_SIZE = 629


# ================================================================
# 2. PROJECT PATHS
# ================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

BENCHMARK_DIR = SCRIPT_DIR.parent

REVISION_DIR = BENCHMARK_DIR.parent

PROJECT_ROOT = REVISION_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"

TRAIN_DIR = DATASET_DIR / "train"

VAL_DIR = DATASET_DIR / "val"

CHECKPOINT_DIR = (
    BENCHMARK_DIR
    / "checkpoints"
    / "efficientnet_b0"
)

LOG_DIR = (
    BENCHMARK_DIR
    / "logs"
    / "efficientnet_b0"
)

RESULT_DIR = (
    BENCHMARK_DIR
    / "results"
    / "efficientnet_b0"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 3. CHECKPOINT FILES
# ================================================================

LATEST_CHECKPOINT = (
    CHECKPOINT_DIR
    / "latest_checkpoint.pth"
)

BEST_CHECKPOINT = (
    CHECKPOINT_DIR
    / "best_model.pth"
)

HISTORY_CSV = (
    LOG_DIR
    / "training_history.csv"
)

RUN_LOG = (
    LOG_DIR
    / "training_log.txt"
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
# 5. LOGGING
# ================================================================

def log(message):

    timestamp = time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    line = (
        f"[{timestamp}] {message}"
    )

    print(line)

    with open(
        RUN_LOG,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            line + "\n"
        )


# ================================================================
# 6. HEADER
# ================================================================

print("=" * 72)
print("R5 — EfficientNet-B0 Benchmark")
print("=" * 72)

print(
    f"Project root: {PROJECT_ROOT}"
)

print(
    f"Training directory: {TRAIN_DIR}"
)

print(
    f"Validation directory: {VAL_DIR}"
)

print(
    f"Device: {DEVICE}"
)

print(
    f"Seed: {SEED}"
)

print()


# ================================================================
# 7. VALIDATE DATASET DIRECTORIES
# ================================================================

if not TRAIN_DIR.exists():

    raise FileNotFoundError(
        f"Training directory not found:\n{TRAIN_DIR}"
    )

if not VAL_DIR.exists():

    raise FileNotFoundError(
        f"Validation directory not found:\n{VAL_DIR}"
    )


# ================================================================
# 8. DATA TRANSFORMS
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


train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        224,
        scale=(0.8, 1.0)
    ),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    transforms.ToTensor(),

    transforms.Normalize(
        IMAGENET_MEAN,
        IMAGENET_STD
    ),
])


val_transform = transforms.Compose([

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
# 9. LOAD DATASETS
# ================================================================

print(
    "Loading training dataset..."
)

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

print(
    "Loading validation dataset..."
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)

print()

print(
    "Classes:"
)

print(
    train_dataset.classes
)

print()

print(
    "Dataset sizes:"
)

print(
    f"Training:   {len(train_dataset)}"
)

print(
    f"Validation: {len(val_dataset)}"
)

print()


if len(train_dataset) != EXPECTED_TRAIN_SIZE:

    raise RuntimeError(
        f"Unexpected training size. "
        f"Expected {EXPECTED_TRAIN_SIZE}, "
        f"found {len(train_dataset)}."
    )

if len(val_dataset) != EXPECTED_VAL_SIZE:

    raise RuntimeError(
        f"Unexpected validation size. "
        f"Expected {EXPECTED_VAL_SIZE}, "
        f"found {len(val_dataset)}."
    )


if train_dataset.classes != val_dataset.classes:

    raise RuntimeError(
        "Training and validation class orders differ."
    )


# ================================================================
# 10. DATA LOADERS
# ================================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=False
)

val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=False
)


# ================================================================
# 11. CREATE EFFICIENTNET-B0
# ================================================================

print("=" * 72)
print("Loading ImageNet-pretrained EfficientNet-B0...")
print("=" * 72)

model = models.efficientnet_b0(
    weights=models.EfficientNet_B0_Weights.DEFAULT
)

in_features = (
    model.classifier[-1].in_features
)

model.classifier[-1] = nn.Linear(
    in_features,
    len(train_dataset.classes)
)

model = model.to(DEVICE)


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
# 13. LOSS / OPTIMIZER / SCHEDULER
# ================================================================

criterion = nn.CrossEntropyLoss(
    label_smoothing=LABEL_SMOOTHING
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=SCHEDULER_FACTOR,
    patience=SCHEDULER_PATIENCE,
    min_lr=MIN_LR
)


# ================================================================
# 14. TRAINING STATE
# ================================================================

start_epoch = 1

best_val_accuracy = 0.0

best_val_loss = None

epochs_without_improvement = 0

training_history = []


# ================================================================
# 15. RESUME FROM CHECKPOINT IF AVAILABLE
# ================================================================

if LATEST_CHECKPOINT.exists():

    print("=" * 72)
    print("PREVIOUS CHECKPOINT FOUND — RESUMING")
    print("=" * 72)

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    start_epoch = (
        checkpoint["epoch"] + 1
    )

    best_val_accuracy = (
        checkpoint["best_val_accuracy"]
    )

    best_val_loss = (
        checkpoint.get(
            "best_val_loss",
            None
        )
    )

    epochs_without_improvement = (
        checkpoint[
            "epochs_without_improvement"
        ]
    )

    training_history = (
        checkpoint.get(
            "training_history",
            []
        )
    )

    print(
        f"Resuming from epoch {start_epoch}"
    )

    print(
        f"Best validation accuracy so far: "
        f"{best_val_accuracy * 100:.4f}%"
    )

    print()


else:

    print("=" * 72)
    print("NO PREVIOUS CHECKPOINT — STARTING FROM EPOCH 1")
    print("=" * 72)

    print()


# ================================================================
# 16. TRAINING FUNCTIONS
# ================================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(images)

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

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return epoch_loss, epoch_accuracy


def validate():

    model.eval()

    running_loss = 0.0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    epoch_loss = (
        running_loss / total
    )

    epoch_accuracy = (
        correct / total
    )

    return epoch_loss, epoch_accuracy


# ================================================================
# 17. START TRAINING
# ================================================================

run_start_time = time.time()

log(
    f"Starting/resuming {EXPERIMENT_NAME}"
)

log(
    f"Seed = {SEED}"
)

log(
    f"Device = {DEVICE}"
)

log(
    f"Maximum runtime per execution = "
    f"{MAX_RUNTIME_HOURS:.2f} hours"
)

log(
    "Independent test set is NOT accessed during training."
)


# ================================================================
# 18. TRAINING LOOP
# ================================================================

for epoch in range(
    start_epoch,
    MAX_EPOCHS + 1
):

    elapsed = (
        time.time()
        - run_start_time
    )

    if (
        elapsed
        >= MAX_RUNTIME_SECONDS
    ):

        log(
            "Maximum execution runtime reached "
            "before starting the next epoch."
        )

        break


    current_lr = optimizer.param_groups[0]["lr"]

    log(
        f"Epoch {epoch}/{MAX_EPOCHS} | "
        f"LR={current_lr:.8f}"
    )

    epoch_start = time.time()

    train_loss, train_accuracy = (
        train_one_epoch()
    )

    val_loss, val_accuracy = (
        validate()
    )

    epoch_time = (
        time.time()
        - epoch_start
    )


    # ------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------

    scheduler.step(
        val_accuracy
    )


    # ------------------------------------------------------------
    # Improvement check
    # ------------------------------------------------------------

    improved = (
        val_accuracy
        > best_val_accuracy
    )

    if improved:

        best_val_accuracy = (
            val_accuracy
        )

        best_val_loss = (
            val_loss
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    # ------------------------------------------------------------
    # History
    # ------------------------------------------------------------

    history_record = {

        "epoch":
            epoch,

        "epoch_time_seconds":
            epoch_time,

        "train_loss":
            train_loss,

        "train_accuracy":
            train_accuracy,

        "val_loss":
            val_loss,

        "val_accuracy":
            val_accuracy,

        "learning_rate":
            current_lr,

        "best_val_accuracy":
            best_val_accuracy,

        "epochs_without_improvement":
            epochs_without_improvement,

    }

    training_history.append(
        history_record
    )


    # ------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------

    log(
        f"Epoch {epoch} complete | "
        f"Train Loss={train_loss:.6f} | "
        f"Train Acc={train_accuracy * 100:.4f}% | "
        f"Val Loss={val_loss:.6f} | "
        f"Val Acc={val_accuracy * 100:.4f}% | "
        f"Time={epoch_time:.2f}s"
    )


    # ------------------------------------------------------------
    # Save latest checkpoint
    # ------------------------------------------------------------

    checkpoint_data = {

        "epoch":
            epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "best_val_accuracy":
            best_val_accuracy,

        "best_val_loss":
            best_val_loss,

        "epochs_without_improvement":
            epochs_without_improvement,

        "training_history":
            training_history,

        "seed":
            SEED,

        "model_name":
            MODEL_NAME,

        "experiment_name":
            EXPERIMENT_NAME,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "label_smoothing":
            LABEL_SMOOTHING,

    }

    torch.save(
        checkpoint_data,
        LATEST_CHECKPOINT
    )


    # ------------------------------------------------------------
    # Save best model
    # ------------------------------------------------------------

    if improved:

        torch.save(
            checkpoint_data,
            BEST_CHECKPOINT
        )

        log(
            f"NEW BEST VALIDATION MODEL | "
            f"Val Acc={val_accuracy * 100:.4f}%"
        )

        log(
            f"Best checkpoint saved: "
            f"{BEST_CHECKPOINT}"
        )

    else:

        log(
            f"No improvement for "
            f"{epochs_without_improvement} epoch(s)."
        )


    # ------------------------------------------------------------
    # Save CSV history
    # ------------------------------------------------------------

    with open(
        HISTORY_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "epoch_time_seconds",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "learning_rate",
                "best_val_accuracy",
                "epochs_without_improvement",
            ]
        )

        writer.writeheader()

        writer.writerows(
            training_history
        )


    # ------------------------------------------------------------
    # Early stopping
    # ------------------------------------------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        log(
            "Early stopping patience reached."
        )

        log(
            f"Best validation accuracy: "
            f"{best_val_accuracy * 100:.4f}%"
        )

        break


    # ------------------------------------------------------------
    # Runtime check after completed epoch
    # ------------------------------------------------------------

    elapsed = (
        time.time()
        - run_start_time
    )

    if (
        elapsed
        >= MAX_RUNTIME_SECONDS
    ):

        log(
            "Maximum execution runtime reached "
            "after completing this epoch."
        )

        break


# ================================================================
# 19. FINAL STATUS
# ================================================================

total_runtime = (
    time.time()
    - run_start_time
)

runtime_hours = (
    total_runtime / 3600
)

print()
print("=" * 72)

log(
    "Training segment ended."
)

log(
    f"Execution time: "
    f"{runtime_hours:.3f} hours"
)

log(
    f"Best validation accuracy so far: "
    f"{best_val_accuracy * 100:.4f}%"
)

if best_val_loss is not None:

    log(
        f"Validation loss at best-accuracy epoch: "
        f"{best_val_loss:.6f}"
    )

log(
    f"Latest checkpoint: "
    f"{LATEST_CHECKPOINT}"
)

log(
    f"Best checkpoint: "
    f"{BEST_CHECKPOINT}"
)

log(
    f"Training history: "
    f"{HISTORY_CSV}"
)

log(
    "Independent test set was NOT accessed."
)

print("=" * 72)


# ================================================================
# 20. SAVE FINAL RUN SUMMARY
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

    "batch_size":
        BATCH_SIZE,

    "max_epochs":
        MAX_EPOCHS,

    "early_stopping_patience":
        EARLY_STOPPING_PATIENCE,

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "label_smoothing":
        LABEL_SMOOTHING,

    "total_parameters":
        total_parameters,

    "trainable_parameters":
        trainable_parameters,

    "best_validation_accuracy":
        best_val_accuracy,

    "best_validation_accuracy_percent":
        best_val_accuracy * 100,

    "best_validation_loss":
        best_val_loss,

    "epochs_completed":
        len(training_history),

    "execution_time_hours":
        runtime_hours,

    "independent_test_accessed":
        False,

}


FINAL_SUMMARY = (
    LOG_DIR
    / "training_summary.json"
)

with open(
    FINAL_SUMMARY,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )