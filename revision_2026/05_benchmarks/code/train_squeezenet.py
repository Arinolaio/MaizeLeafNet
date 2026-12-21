"""
R5 — SqueezeNet 1.1 Benchmark
--------------------------------
Purpose:
    Benchmark the proposed MaizeLeafNet against a lightweight
    ImageNet-pretrained CNN.

Dataset:
    Training:   2,927 images
    Validation:   629 images
    Independent test: 630 images (NEVER accessed here)

Configuration:
    Seed: 42
    Device: CPU
    Input: 224 x 224
    Batch size: 32
    Maximum epochs: 50
    Early stopping patience: 10
    Initial learning rate: 1e-4
    Optimizer: AdamW
    Weight decay: 1e-4
    Loss: CrossEntropyLoss(label_smoothing=0.1)
    Scheduler: ReduceLROnPlateau

Runtime:
    Maximum ~2 hours per execution.
    Training automatically saves a resumable checkpoint.
"""

import os
import sys
import time
import random
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# ============================================================
# PROJECT PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BENCHMARK_DIR.parent.parent

TRAIN_DIR = PROJECT_ROOT / "dataset" / "train"
VAL_DIR = PROJECT_ROOT / "dataset" / "val"

CHECKPOINT_DIR = BENCHMARK_DIR / "checkpoints" / "squeezenet"
LOG_DIR = BENCHMARK_DIR / "logs" / "squeezenet"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest_checkpoint.pth"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
HISTORY_FILE = LOG_DIR / "training_history.csv"


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

MAX_RUNTIME_SECONDS = 2 * 60 * 60

NUM_CLASSES = 4
CLASS_NAMES_EXPECTED = ["Blight", "Healthy", "Rust", "Spot"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


set_seed(SEED)


# ============================================================
# TRANSFORMS
# ============================================================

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
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# DATASETS
# ============================================================

print("=" * 70)
print("R5 — SqueezeNet 1.1 Benchmark")
print("=" * 70)

print(f"Project root: {PROJECT_ROOT}")
print(f"Training directory: {TRAIN_DIR}")
print(f"Validation directory: {VAL_DIR}")
print(f"Device: {DEVICE}")
print(f"Seed: {SEED}")
print()

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Training directory not found:\n{TRAIN_DIR}"
    )

if not VAL_DIR.exists():
    raise FileNotFoundError(
        f"Validation directory not found:\n{VAL_DIR}"
    )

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

if train_dataset.classes != CLASS_NAMES_EXPECTED:
    raise RuntimeError(
        f"Unexpected class order.\n"
        f"Expected: {CLASS_NAMES_EXPECTED}\n"
        f"Found:    {train_dataset.classes}"
    )

if val_dataset.classes != CLASS_NAMES_EXPECTED:
    raise RuntimeError(
        f"Unexpected validation class order.\n"
        f"Expected: {CLASS_NAMES_EXPECTED}\n"
        f"Found:    {val_dataset.classes}"
    )

print()
print("Dataset sizes:")
print(f"Training:   {len(train_dataset)}")
print(f"Validation: {len(val_dataset)}")
print()


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)


# ============================================================
# MODEL
# ============================================================

print("=" * 70)
print("Loading ImageNet-pretrained SqueezeNet 1.1...")
print("=" * 70)

weights = models.SqueezeNet1_1_Weights.DEFAULT

model = models.squeezenet1_1(
    weights=weights
)

# Replace the final classifier for four disease classes.
model.classifier[1] = nn.Conv2d(
    512,
    NUM_CLASSES,
    kernel_size=1
)

model.num_classes = NUM_CLASSES

model = model.to(DEVICE)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(f"Total parameters:     {total_parameters:,}")
print(f"Trainable parameters: {trainable_parameters:,}")
print()


# ============================================================
# LOSS / OPTIMIZER / SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss(
    label_smoothing=0.1
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=1e-5
)


# ============================================================
# CHECKPOINT STATE
# ============================================================

start_epoch = 1
best_val_accuracy = 0.0
best_val_loss = None
epochs_without_improvement = 0

history = []


# ============================================================
# LOAD PREVIOUS CHECKPOINT
# ============================================================

if LATEST_CHECKPOINT.exists():

    print("=" * 70)
    print("PREVIOUS CHECKPOINT FOUND — RESUMING")
    print("=" * 70)

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    start_epoch = checkpoint["epoch"] + 1

    best_val_accuracy = checkpoint["best_val_accuracy"]
    best_val_loss = checkpoint.get("best_val_loss", None)

    epochs_without_improvement = checkpoint[
        "epochs_without_improvement"
    ]

    history = checkpoint.get("history", [])

    print(f"Resuming from epoch {start_epoch}")
    print(
        f"Best validation accuracy so far: "
        f"{best_val_accuracy:.4f}%"
    )

    if best_val_loss is not None:
        print(
            f"Validation loss at best epoch: "
            f"{best_val_loss:.6f}"
        )

    print()

else:

    print("=" * 70)
    print("NO PREVIOUS CHECKPOINT — STARTING FROM EPOCH 1")
    print("=" * 70)
    print()


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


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

        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# HISTORY FILE
# ============================================================

def save_history():

    with open(
        HISTORY_FILE,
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
                "learning_rate"
            ]
        )

        writer.writeheader()

        for row in history:
            writer.writerow(row)


# ============================================================
# MAIN TRAINING LOOP
# ============================================================

training_start_time = time.time()

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Starting/resuming r5_squeezenet"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Seed = {SEED}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Device = {DEVICE}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Maximum runtime per execution = 2.00 hours"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Independent test set is NOT accessed during training."
)

print()


if start_epoch > NUM_EPOCHS:

    print("Training has already reached the maximum epoch count.")
    print(
        f"Final best validation accuracy: "
        f"{best_val_accuracy:.4f}%"
    )
    sys.exit(0)


for epoch in range(start_epoch, NUM_EPOCHS + 1):

    elapsed = time.time() - training_start_time

    if elapsed >= MAX_RUNTIME_SECONDS:
        print()
        print(
            "Maximum runtime reached before starting "
            f"epoch {epoch}."
        )
        print("Training will resume from the saved checkpoint.")
        break

    epoch_start_time = time.time()

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Epoch {epoch}/{NUM_EPOCHS} | "
        f"LR={current_lr:.8f}"
    )

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate()

    epoch_time = time.time() - epoch_start_time

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Epoch {epoch} complete | "
        f"Train Loss={train_loss:.6f} | "
        f"Train Acc={train_accuracy:.4f}% | "
        f"Val Loss={val_loss:.6f} | "
        f"Val Acc={val_accuracy:.4f}% | "
        f"Time={epoch_time:.2f}s"
    )

    history.append({
        "epoch": epoch,
        "epoch_time_seconds": epoch_time,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "learning_rate": current_lr
    })

    scheduler.step(val_accuracy)

    # --------------------------------------------------------
    # BEST CHECKPOINT
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_accuracy": best_val_accuracy,
                "best_val_loss": best_val_loss,
                "epochs_without_improvement":
                    epochs_without_improvement,
                "seed": SEED,
                "model_name": "SqueezeNet1_1",
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES_EXPECTED,
                "total_parameters": total_parameters,
                "trainable_parameters":
                    trainable_parameters
            },
            BEST_CHECKPOINT
        )

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"NEW BEST VALIDATION MODEL | "
            f"Val Acc={best_val_accuracy:.4f}%"
        )

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Best checkpoint saved: {BEST_CHECKPOINT}"
        )

    else:

        epochs_without_improvement += 1

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"No improvement for "
            f"{epochs_without_improvement} epoch(s)."
        )

    # --------------------------------------------------------
    # ALWAYS SAVE RESUMABLE CHECKPOINT AFTER COMPLETED EPOCH
    # --------------------------------------------------------

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_accuracy": best_val_accuracy,
            "best_val_loss": best_val_loss,
            "epochs_without_improvement":
                epochs_without_improvement,
            "seed": SEED,
            "model_name": "SqueezeNet1_1",
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES_EXPECTED,
            "total_parameters": total_parameters,
            "trainable_parameters":
                trainable_parameters,
            "history": history
        },
        LATEST_CHECKPOINT
    )

    save_history()

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Resumable checkpoint saved — "
        f"next epoch will be {epoch + 1}."
    )

    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Early stopping patience reached."
        )

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Best validation accuracy: "
            f"{best_val_accuracy:.4f}%"
        )

        break

    # --------------------------------------------------------
    # 2-HOUR RUNTIME CHECK
    # --------------------------------------------------------

    elapsed = time.time() - training_start_time

    if elapsed >= MAX_RUNTIME_SECONDS:

        print()
        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"2-hour runtime limit reached."
        )

        print(
            "Training segment ended safely after "
            f"completed epoch {epoch}."
        )

        print(
            f"Resume from epoch {epoch + 1} "
            f"using the saved latest checkpoint."
        )

        break


# ============================================================
# FINAL SEGMENT SUMMARY
# ============================================================

execution_time = time.time() - training_start_time

print()
print("=" * 70)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Training segment ended."
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Execution time: "
    f"{execution_time / 3600:.3f} hours"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Best validation accuracy so far: "
    f"{best_val_accuracy:.4f}%"
)

if best_val_loss is not None:

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Validation loss at best-accuracy epoch: "
        f"{best_val_loss:.6f}"
    )

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Latest checkpoint: {LATEST_CHECKPOINT}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Best checkpoint: {BEST_CHECKPOINT}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Training history: {HISTORY_FILE}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Independent test set was NOT accessed."
)

print("=" * 70)