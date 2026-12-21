"""
R5 — MobileNetV3-Small Benchmark Training
===========================================

Purpose:
    Same-dataset benchmark against the authoritative MaizeLeafNet model.

Model:
    MobileNetV3-Small with ImageNet-pretrained weights.

Experimental controls:
    Seed = 42
    Input size = 224 x 224
    Dataset:
        train = 2,927 images
        val   =   629 images
        test  =   630 images (NOT accessed during training)

Training:
    Maximum epochs = 50
    Batch size = 32
    Optimizer = AdamW
    Initial learning rate = 1e-4
    Weight decay = 1e-4
    CrossEntropyLoss(label_smoothing=0.1)
    Gradient clipping = 1.0
    ReduceLROnPlateau
    Early stopping patience = 10

Execution:
    Approximately 2 hours maximum per script execution.
    Training automatically resumes from the latest checkpoint.

IMPORTANT:
    The independent test directory is intentionally NOT loaded
    anywhere in this training script.
"""

from pathlib import Path
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# ================================================================
# 1. EXPERIMENT IDENTIFICATION
# ================================================================

EXPERIMENT_NAME = "r5_mobilenetv3_small"
SEED = 42

MAX_EPOCHS = 50
BATCH_SIZE = 32

# Transfer-learning learning rate.
# Lower than the original MaizeLeafNet scratch-training LR.
LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
GRADIENT_CLIP_NORM = 1.0

EARLY_STOPPING_PATIENCE = 10

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3
MIN_LR = 1e-5

# Approximately two hours per execution.
# The current epoch is always allowed to finish.
MAX_RUNTIME_SECONDS = 2 * 60 * 60

NUM_WORKERS = 0


# ================================================================
# 2. PROJECT PATHS
# ================================================================

# File location:
# revision_2026/05_benchmarks/code/train_mobilenetv3_small.py

SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = SCRIPT_DIR.parent
REVISION_DIR = BENCHMARK_DIR.parent
PROJECT_ROOT = REVISION_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"

# IMPORTANT:
# TEST_DIR is defined only for documentation/reference.
# It is NEVER loaded by this training script.
TEST_DIR = DATASET_DIR / "test"

CHECKPOINT_DIR = (
    BENCHMARK_DIR
    / "checkpoints"
    / "mobilenetv3_small"
)

LOG_DIR = (
    BENCHMARK_DIR
    / "logs"
    / "mobilenetv3_small"
)

RESULT_DIR = (
    BENCHMARK_DIR
    / "results"
    / "mobilenetv3_small"
)

CONFIG_DIR = (
    BENCHMARK_DIR
    / "benchmark_config"
    / "mobilenetv3_small"
)

for directory in [
    CHECKPOINT_DIR,
    LOG_DIR,
    RESULT_DIR,
    CONFIG_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ================================================================
# 3. DEVICE
# ================================================================

DEVICE = torch.device("cpu")


# ================================================================
# 4. REPRODUCIBILITY
# ================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # CPU-only execution.
    # These are included for explicit reproducibility.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


set_seed(SEED)


# ================================================================
# 5. SAVE CONFIGURATION
# ================================================================

CONFIG = {
    "experiment": EXPERIMENT_NAME,
    "model": "MobileNetV3-Small",
    "pretrained": True,
    "pretrained_source": "ImageNet-1K",
    "seed": SEED,
    "device": str(DEVICE),
    "python_version": sys.version,
    "pytorch_version": torch.__version__,
    "torchvision_version": __import__("torchvision").__version__,

    "dataset_root": str(DATASET_DIR),
    "train_directory": str(TRAIN_DIR),
    "validation_directory": str(VAL_DIR),
    "test_directory": str(TEST_DIR),

    "test_access_during_training": False,

    "input_size": [224, 224],
    "batch_size": BATCH_SIZE,

    "max_epochs": MAX_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "label_smoothing": LABEL_SMOOTHING,
    "gradient_clip_norm": GRADIENT_CLIP_NORM,

    "scheduler": "ReduceLROnPlateau",
    "scheduler_mode": "max",
    "scheduler_factor": SCHEDULER_FACTOR,
    "scheduler_patience": SCHEDULER_PATIENCE,
    "min_lr": MIN_LR,

    "early_stopping_patience": EARLY_STOPPING_PATIENCE,

    "max_runtime_seconds": MAX_RUNTIME_SECONDS,

    "num_workers": NUM_WORKERS,
}

CONFIG_PATH = CONFIG_DIR / "config.json"

with open(CONFIG_PATH, "w", encoding="utf-8") as f:
    json.dump(CONFIG, f, indent=4, default=str)


# ================================================================
# 6. VERIFY DATASET PATHS
# ================================================================

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Training directory not found:\n{TRAIN_DIR}"
    )

if not VAL_DIR.exists():
    raise FileNotFoundError(
        f"Validation directory not found:\n{VAL_DIR}"
    )

# We deliberately do NOT require TEST_DIR here.
# This helps ensure that training does not depend on the test set.


# ================================================================
# 7. DATA TRANSFORMS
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
# 8. DATASETS
# ================================================================

print("=" * 70)
print("R5 — MobileNetV3-Small Benchmark")
print("=" * 70)

print(f"Project root: {PROJECT_ROOT}")
print(f"Training directory: {TRAIN_DIR}")
print(f"Validation directory: {VAL_DIR}")
print(f"Device: {DEVICE}")
print(f"Seed: {SEED}")
print()

print("Loading training dataset...")

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

print("Loading validation dataset...")

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)

print()
print("Classes:")
print(train_dataset.classes)

print()
print("Dataset sizes:")
print(f"Training:   {len(train_dataset)}")
print(f"Validation: {len(val_dataset)}")
print()

if len(train_dataset) != 2927:
    print(
        "WARNING: Training count differs from the authoritative "
        "2,927-image count."
    )

if len(val_dataset) != 629:
    print(
        "WARNING: Validation count differs from the authoritative "
        "629-image count."
    )


# ================================================================
# 9. DATA LOADERS
# ================================================================

# Explicit generator allows its RNG state to be saved/restored
# with checkpoints.

train_generator = torch.Generator()
train_generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=train_generator,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False,
)


# ================================================================
# 10. CREATE MODEL
# ================================================================

print("=" * 70)
print("Loading ImageNet-pretrained MobileNetV3-Small...")
print("=" * 70)

weights = models.MobileNet_V3_Small_Weights.DEFAULT

model = models.mobilenet_v3_small(
    weights=weights
)

# Replace ImageNet's 1000-class classifier with our 4-class classifier.

in_features = model.classifier[-1].in_features

model.classifier[-1] = nn.Linear(
    in_features,
    len(train_dataset.classes)
)

model = model.to(DEVICE)


# ================================================================
# 11. MODEL PARAMETER COUNT
# ================================================================

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print()
print(f"Total parameters:     {total_parameters:,}")
print(f"Trainable parameters: {trainable_parameters:,}")
print()


# ================================================================
# 12. LOSS / OPTIMIZER / SCHEDULER
# ================================================================

criterion = nn.CrossEntropyLoss(
    label_smoothing=LABEL_SMOOTHING
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=SCHEDULER_FACTOR,
    patience=SCHEDULER_PATIENCE,
    min_lr=MIN_LR,
)


# ================================================================
# 13. CHECKPOINT PATHS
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
# 14. CHECKPOINT / RNG FUNCTIONS
# ================================================================

def capture_rng_state():
    """
    Save RNG states so a resumed experiment can continue
    reproducibly.
    """

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "train_generator": train_generator.get_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state):
    """
    Restore RNG states from a checkpoint.
    """

    if state is None:
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    train_generator.set_state(
        state["train_generator"]
    )

    if (
        torch.cuda.is_available()
        and "cuda" in state
    ):
        torch.cuda.set_rng_state_all(
            state["cuda"]
        )


# ================================================================
# 15. RESUME VARIABLES
# ================================================================

start_epoch = 1

best_val_accuracy = -float("inf")
best_val_loss = float("inf")

epochs_without_improvement = 0

history = []


# ================================================================
# 16. RESUME FROM CHECKPOINT IF AVAILABLE
# ================================================================

if LATEST_CHECKPOINT.exists():

    print("=" * 70)
    print("CHECKPOINT FOUND — RESUMING TRAINING")
    print("=" * 70)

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

    best_val_accuracy = checkpoint[
        "best_val_accuracy"
    ]

    best_val_loss = checkpoint[
        "best_val_loss"
    ]

    epochs_without_improvement = checkpoint[
        "epochs_without_improvement"
    ]

    history = checkpoint.get(
        "history",
        []
    )

    restore_rng_state(
        checkpoint.get("rng_state")
    )

    print(
        f"Resuming from epoch {start_epoch}"
    )

    print(
        f"Best validation accuracy so far: "
        f"{best_val_accuracy:.6f}"
    )

    print()


else:

    print("=" * 70)
    print("NO PREVIOUS CHECKPOINT — STARTING FROM EPOCH 1")
    print("=" * 70)
    print()


# ================================================================
# 17. LOGGING FUNCTIONS
# ================================================================

def write_log(message):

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
        f.write(line + "\n")


def save_history():

    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "learning_rate",
        "epoch_time_seconds",
        "elapsed_runtime_seconds",
    ]

    with open(
        HISTORY_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in history:
            writer.writerow(row)


# ================================================================
# 18. TRAINING FUNCTION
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

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP_NORM
        )

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        predictions = (
            outputs.argmax(dim=1)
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

    return (
        epoch_loss,
        epoch_accuracy
    )


# ================================================================
# 19. VALIDATION FUNCTION
# ================================================================

@torch.no_grad()
def validate():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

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

        predictions = (
            outputs.argmax(dim=1)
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

    return (
        epoch_loss,
        epoch_accuracy
    )


# ================================================================
# 20. CHECKPOINT SAVING
# ================================================================

def build_checkpoint(
    epoch,
    best_accuracy,
    best_loss,
    no_improvement,
    elapsed_runtime
):

    return {

        "experiment":
            EXPERIMENT_NAME,

        "model":
            "MobileNetV3-Small",

        "pretrained":
            True,

        "pretrained_source":
            "ImageNet-1K",

        "seed":
            SEED,

        "epoch":
            epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "best_val_accuracy":
            best_accuracy,

        "best_val_loss":
            best_loss,

        "epochs_without_improvement":
            no_improvement,

        "history":
            history,

        "rng_state":
            capture_rng_state(),

        "elapsed_runtime_seconds":
            elapsed_runtime,

        "classes":
            train_dataset.classes,

        "train_size":
            len(train_dataset),

        "validation_size":
            len(val_dataset),

        "input_size":
            [224, 224],

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "label_smoothing":
            LABEL_SMOOTHING,

        "gradient_clip_norm":
            GRADIENT_CLIP_NORM,
    }


# ================================================================
# 21. TRAINING LOOP
# ================================================================

training_start_time = time.time()

write_log(
    f"Starting/resuming {EXPERIMENT_NAME}"
)

write_log(
    f"Seed = {SEED}"
)

write_log(
    f"Device = {DEVICE}"
)

write_log(
    f"Maximum runtime per execution = "
    f"{MAX_RUNTIME_SECONDS / 3600:.2f} hours"
)

write_log(
    "Independent test set is NOT accessed during training."
)


for epoch in range(
    start_epoch,
    MAX_EPOCHS + 1
):

    epoch_start_time = time.time()

    elapsed_before_epoch = (
        time.time()
        - training_start_time
    )

    # If we have already reached the time boundary,
    # stop before beginning another epoch.
    if (
        elapsed_before_epoch
        >= MAX_RUNTIME_SECONDS
    ):

        write_log(
            "Two-hour execution boundary reached "
            "before starting the next epoch."
        )

        break

    current_lr = (
        optimizer.param_groups[0]["lr"]
    )

    write_log(
        f"Epoch {epoch}/{MAX_EPOCHS} "
        f"| LR={current_lr:.8f}"
    )

    # ------------------------------------------------------------
    # TRAIN
    # ------------------------------------------------------------

    train_loss, train_accuracy = (
        train_one_epoch()
    )

    # ------------------------------------------------------------
    # VALIDATE
    # ------------------------------------------------------------

    val_loss, val_accuracy = (
        validate()
    )

    # ------------------------------------------------------------
    # SCHEDULER
    # ------------------------------------------------------------

    scheduler.step(
        val_accuracy
    )

    epoch_time = (
        time.time()
        - epoch_start_time
    )

    elapsed_runtime = (
        time.time()
        - training_start_time
    )

    # ------------------------------------------------------------
    # IMPROVEMENT CHECK
    # ------------------------------------------------------------

    improved = False

    if val_accuracy > best_val_accuracy:

        improved = True

    elif (
        val_accuracy == best_val_accuracy
        and val_loss < best_val_loss
    ):

        improved = True

    if improved:

        best_val_accuracy = val_accuracy
        best_val_loss = val_loss
        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    # ------------------------------------------------------------
    # HISTORY
    # ------------------------------------------------------------

    history.append({

        "epoch":
            epoch,

        "train_loss":
            train_loss,

        "train_accuracy":
            train_accuracy,

        "val_loss":
            val_loss,

        "val_accuracy":
            val_accuracy,

        "learning_rate":
            optimizer.param_groups[0]["lr"],

        "epoch_time_seconds":
            epoch_time,

        "elapsed_runtime_seconds":
            elapsed_runtime,
    })

    save_history()

    # ------------------------------------------------------------
    # LOG RESULTS
    # ------------------------------------------------------------

    write_log(
        f"Epoch {epoch} complete | "
        f"Train Loss={train_loss:.6f} | "
        f"Train Acc={train_accuracy * 100:.4f}% | "
        f"Val Loss={val_loss:.6f} | "
        f"Val Acc={val_accuracy * 100:.4f}% | "
        f"Time={epoch_time:.2f}s"
    )

    if improved:

        write_log(
            f"NEW BEST VALIDATION MODEL | "
            f"Val Acc={best_val_accuracy * 100:.4f}%"
        )

    else:

        write_log(
            f"No improvement for "
            f"{epochs_without_improvement} epoch(s)."
        )

    # ------------------------------------------------------------
    # SAVE LATEST CHECKPOINT
    # ------------------------------------------------------------

    checkpoint = build_checkpoint(
        epoch=epoch,
        best_accuracy=best_val_accuracy,
        best_loss=best_val_loss,
        no_improvement=epochs_without_improvement,
        elapsed_runtime=elapsed_runtime
    )

    torch.save(
        checkpoint,
        LATEST_CHECKPOINT
    )

    # ------------------------------------------------------------
    # SAVE BEST CHECKPOINT
    # ------------------------------------------------------------

    if improved:

        torch.save(
            checkpoint,
            BEST_CHECKPOINT
        )

        write_log(
            f"Best checkpoint saved: "
            f"{BEST_CHECKPOINT}"
        )

    # ------------------------------------------------------------
    # EARLY STOPPING
    # ------------------------------------------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        write_log(
            "Early stopping patience reached."
        )

        write_log(
            f"Best validation accuracy: "
            f"{best_val_accuracy * 100:.4f}%"
        )

        break

    # ------------------------------------------------------------
    # TWO-HOUR EXECUTION BOUNDARY
    # ------------------------------------------------------------

    if (
        elapsed_runtime
        >= MAX_RUNTIME_SECONDS
    ):

        write_log(
            "Approximately two-hour execution "
            "boundary reached."
        )

        write_log(
            "Latest checkpoint has been saved."
        )

        write_log(
            "Run the same script again to continue."
        )

        break


# ================================================================
# 22. FINAL EXECUTION STATUS
# ================================================================

total_execution_time = (
    time.time()
    - training_start_time
)

write_log("=" * 70)

if (
    start_epoch > MAX_EPOCHS
):

    write_log(
        "Training was already complete before this run."
    )

elif (
    not BEST_CHECKPOINT.exists()
):

    write_log(
        "No best checkpoint exists yet."
    )

elif (
    history
    and history[-1]["epoch"] >= MAX_EPOCHS
):

    write_log(
        "Maximum training epochs reached."
    )

else:

    write_log(
        "Training segment ended."
    )

write_log(
    f"Execution time: "
    f"{total_execution_time / 3600:.3f} hours"
)

write_log(
    f"Best validation accuracy so far: "
    f"{best_val_accuracy * 100:.4f}%"
)

write_log(
    f"Best validation loss so far: "
    f"{best_val_loss:.6f}"
)

write_log(
    f"Latest checkpoint: "
    f"{LATEST_CHECKPOINT}"
)

write_log(
    f"Best checkpoint: "
    f"{BEST_CHECKPOINT}"
)

write_log(
    f"Training history: "
    f"{HISTORY_CSV}"
)

write_log(
    "Independent test set was NOT accessed."
)

write_log("=" * 70)