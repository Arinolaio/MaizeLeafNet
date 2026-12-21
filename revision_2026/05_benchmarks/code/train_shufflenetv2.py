"""
R5 — ShuffleNetV2 1.0x Benchmark Training
==========================================

Controlled benchmark against the authoritative MaizeLeafNet setup.

Protocol:
    Seed: 42
    Device: CPU
    Training set: 2,927 images
    Validation set: 629 images
    Independent test set: NOT accessed during training

Model:
    ShuffleNetV2 1.0x
    ImageNet-pretrained

Training:
    Maximum epochs: 50
    Early stopping patience: 10
    Batch size: 32
    Initial learning rate: 0.0001
    Optimizer: AdamW
    Weight decay: 1e-4
    Loss: CrossEntropyLoss(label_smoothing=0.1)
    Scheduler: ReduceLROnPlateau
    Maximum execution time per run: 2 hours

IMPORTANT:
    The script saves BOTH:
        latest_checkpoint.pth
        best_model.pth

    latest_checkpoint.pth is used for resuming training.
    best_model.pth is used later for independent-test evaluation.

    The independent test set is NEVER accessed here.
"""

from pathlib import Path
import random
import time
import csv

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models


# ================================================================
# 1. CONFIGURATION
# ================================================================

EXPERIMENT_NAME = "r5_shufflenetv2"

MODEL_NAME = "ShuffleNetV2_1.0x"

SEED = 42

DEVICE = torch.device("cpu")

NUM_EPOCHS = 50

BATCH_SIZE = 32

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 1e-4

LABEL_SMOOTHING = 0.1

EARLY_STOPPING_PATIENCE = 10

SCHEDULER_PATIENCE = 3

SCHEDULER_FACTOR = 0.5

MIN_LR = 1e-5

MAX_RUNTIME_SECONDS = 2 * 60 * 60

NUM_WORKERS = 0


# ================================================================
# 2. PATHS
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
    / "shufflenetv2"
)

LOG_DIR = (
    BENCHMARK_DIR
    / "logs"
    / "shufflenetv2"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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


# ================================================================
# 3. REPRODUCIBILITY
# ================================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


set_seed(SEED)


# ================================================================
# 4. HEADER
# ================================================================

print("=" * 70)
print("R5 — ShuffleNetV2 1.0x Benchmark")
print("=" * 70)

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
# 5. CHECK DIRECTORIES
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
# 6. TRANSFORMS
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
# 7. LOAD DATASETS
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
    f"Classes:\n{train_dataset.classes}"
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


EXPECTED_CLASSES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot",
]


if train_dataset.classes != EXPECTED_CLASSES:

    raise RuntimeError(
        "Unexpected training class order.\n"
        f"Expected: {EXPECTED_CLASSES}\n"
        f"Found: {train_dataset.classes}"
    )


if val_dataset.classes != EXPECTED_CLASSES:

    raise RuntimeError(
        "Unexpected validation class order.\n"
        f"Expected: {EXPECTED_CLASSES}\n"
        f"Found: {val_dataset.classes}"
    )


if len(train_dataset) != 2927:

    raise RuntimeError(
        f"Expected 2927 training images, "
        f"found {len(train_dataset)}"
    )


if len(val_dataset) != 629:

    raise RuntimeError(
        f"Expected 629 validation images, "
        f"found {len(val_dataset)}"
    )


# ================================================================
# 8. DATA LOADERS
# ================================================================

train_loader = torch.utils.data.DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=False
)


val_loader = torch.utils.data.DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=False
)


# ================================================================
# 9. CREATE MODEL
# ================================================================

print("=" * 70)
print("Loading ImageNet-pretrained ShuffleNetV2 1.0x...")
print("=" * 70)


try:

    model = models.shufflenet_v2_x1_0(
        weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT
    )

except AttributeError:

    model = models.shufflenet_v2_x1_0(
        pretrained=True
    )


# ---------------------------------------------------------------
# Replace classifier
# ---------------------------------------------------------------

in_features = (
    model.fc.in_features
)

model.fc = nn.Linear(
    in_features,
    len(train_dataset.classes)
)

model = model.to(DEVICE)


# ================================================================
# 10. PARAMETER COUNT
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

print()

print(
    f"Total parameters:     {total_parameters:,}"
)

print(
    f"Trainable parameters: {trainable_parameters:,}"
)

print()


# ================================================================
# 11. LOSS / OPTIMIZER / SCHEDULER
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
# 12. TRAINING STATE
# ================================================================

start_epoch = 1

best_val_accuracy = 0.0

best_val_loss = None

epochs_without_improvement = 0

training_history = []


# ================================================================
# 13. RESUME CHECKPOINT
# ================================================================

if LATEST_CHECKPOINT.exists():

    print("=" * 70)
    print("PREVIOUS CHECKPOINT FOUND — RESUMING")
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

    best_val_accuracy = checkpoint.get(
        "best_val_accuracy",
        0.0
    )

    best_val_loss = checkpoint.get(
        "best_val_loss",
        None
    )

    epochs_without_improvement = checkpoint.get(
        "epochs_without_improvement",
        0
    )

    training_history = checkpoint.get(
        "training_history",
        []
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

    print("=" * 70)
    print("NO PREVIOUS CHECKPOINT — STARTING FROM EPOCH 1")
    print("=" * 70)

    print()


# ================================================================
# 14. CSV INITIALIZATION
# ================================================================

if not HISTORY_CSV.exists():

    with open(
        HISTORY_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "epoch_time_seconds",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "learning_rate",
            "is_best"
        ])


# ================================================================
# 15. RUNTIME CONTROL
# ================================================================

script_start_time = time.perf_counter()


print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Starting/resuming {EXPERIMENT_NAME}"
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


# ================================================================
# 16. TRAINING LOOP
# ================================================================

for epoch in range(
    start_epoch,
    NUM_EPOCHS + 1
):

    elapsed = (
        time.perf_counter()
        - script_start_time
    )

    if elapsed >= MAX_RUNTIME_SECONDS:

        print()
        print(
            "Maximum 2-hour execution limit reached "
            "before starting the next epoch."
        )

        break


    epoch_start_time = (
        time.perf_counter()
    )


    current_lr = (
        optimizer.param_groups[0]["lr"]
    )


    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Epoch {epoch}/{NUM_EPOCHS} | "
        f"LR={current_lr:.8f}"
    )


    # ============================================================
    # TRAINING
    # ============================================================

    model.train()

    running_train_loss = 0.0

    correct_train = 0

    total_train = 0


    for images, labels in train_loader:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)


        optimizer.zero_grad()


        outputs = model(images)


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        optimizer.step()


        running_train_loss += (
            loss.item()
            * images.size(0)
        )


        predictions = outputs.argmax(
            dim=1
        )


        correct_train += (
            (predictions == labels)
            .sum()
            .item()
        )


        total_train += (
            labels.size(0)
        )


    train_loss = (
        running_train_loss
        / total_train
    )

    train_accuracy = (
        correct_train
        / total_train
    )


    # ============================================================
    # VALIDATION
    # ============================================================

    model.eval()

    running_val_loss = 0.0

    correct_val = 0

    total_val = 0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)


            outputs = model(images)


            loss = criterion(
                outputs,
                labels
            )


            running_val_loss += (
                loss.item()
                * images.size(0)
            )


            predictions = outputs.argmax(
                dim=1
            )


            correct_val += (
                (predictions == labels)
                .sum()
                .item()
            )


            total_val += (
                labels.size(0)
            )


    val_loss = (
        running_val_loss
        / total_val
    )

    val_accuracy = (
        correct_val
        / total_val
    )


    # ============================================================
    # SCHEDULER
    # ============================================================

    scheduler.step(
        val_accuracy
    )


    epoch_time = (
        time.perf_counter()
        - epoch_start_time
    )


    # ============================================================
    # BEST MODEL CHECK
    # ============================================================

    is_best = (
        val_accuracy
        > best_val_accuracy
    )


    if is_best:

        best_val_accuracy = (
            val_accuracy
        )

        best_val_loss = (
            val_loss
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    # ============================================================
    # PRINT EPOCH RESULT
    # ============================================================

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Epoch {epoch} complete | "
        f"Train Loss={train_loss:.6f} | "
        f"Train Acc={train_accuracy * 100:.4f}% | "
        f"Val Loss={val_loss:.6f} | "
        f"Val Acc={val_accuracy * 100:.4f}% | "
        f"Time={epoch_time:.2f}s"
    )


    if is_best:

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"NEW BEST VALIDATION MODEL | "
            f"Val Acc={val_accuracy * 100:.4f}%"
        )

    else:

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"No improvement for "
            f"{epochs_without_improvement} epoch(s)."
        )


    # ============================================================
    # HISTORY
    # ============================================================

    history_entry = {

        "epoch":
            int(epoch),

        "epoch_time_seconds":
            float(epoch_time),

        "train_loss":
            float(train_loss),

        "train_accuracy":
            float(train_accuracy),

        "val_loss":
            float(val_loss),

        "val_accuracy":
            float(val_accuracy),

        "learning_rate":
            float(current_lr),

        "is_best":
            bool(is_best)
    }


    training_history.append(
        history_entry
    )


    # ============================================================
    # SAVE CSV
    # ============================================================

    with open(
        HISTORY_CSV,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([

            epoch,

            f"{epoch_time:.6f}",

            f"{train_loss:.10f}",

            f"{train_accuracy:.10f}",

            f"{val_loss:.10f}",

            f"{val_accuracy:.10f}",

            f"{current_lr:.10f}",

            is_best
        ])


    # ============================================================
    # SAVE BEST MODEL
    # ============================================================

    if is_best:

        best_checkpoint = {

            "epoch":
                int(epoch),

            "seed":
                SEED,

            "model_name":
                MODEL_NAME,

            "model_state_dict":
                model.state_dict(),

            "best_val_accuracy":
                float(best_val_accuracy),

            "best_val_loss":
                float(best_val_loss),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "training_history":
                training_history,
        }


        torch.save(
            best_checkpoint,
            BEST_CHECKPOINT
        )


        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Best checkpoint saved: "
            f"{BEST_CHECKPOINT}"
        )


    # ============================================================
    # SAVE LATEST RESUMABLE CHECKPOINT
    # ============================================================

    latest_checkpoint = {

        "epoch":
            int(epoch),

        "seed":
            SEED,

        "model_name":
            MODEL_NAME,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "best_val_accuracy":
            float(best_val_accuracy),

        "best_val_loss":
            (
                float(best_val_loss)
                if best_val_loss is not None
                else None
            ),

        "epochs_without_improvement":
            int(epochs_without_improvement),

        "training_history":
            training_history,
    }


    torch.save(
        latest_checkpoint,
        LATEST_CHECKPOINT
    )


    # ============================================================
    # EARLY STOPPING
    # ============================================================

    if epochs_without_improvement >= (
        EARLY_STOPPING_PATIENCE
    ):

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Early stopping patience reached."
        )

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"Best validation accuracy: "
            f"{best_val_accuracy * 100:.4f}%"
        )

        break


    # ============================================================
    # 2-HOUR CHECK
    # ============================================================

    elapsed = (
        time.perf_counter()
        - script_start_time
    )


    if elapsed >= MAX_RUNTIME_SECONDS:

        print()

        print(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"2-hour execution limit reached "
            f"after completed epoch {epoch}."
        )

        print(
            "The latest checkpoint has been saved."
        )

        break


# ================================================================
# 17. FINAL STATUS
# ================================================================

execution_time = (
    time.perf_counter()
    - script_start_time
)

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
    f"{best_val_accuracy * 100:.4f}%"
)

if best_val_loss is not None:

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
        f"Best validation loss so far: "
        f"{best_val_loss:.6f}"
    )


print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Latest checkpoint: "
    f"{LATEST_CHECKPOINT}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Best checkpoint: "
    f"{BEST_CHECKPOINT}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Training history: "
    f"{HISTORY_CSV}"
)

print(
    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
    f"Independent test set was NOT accessed."
)

print("=" * 70)