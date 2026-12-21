# ================================================================
# MAIZELEAFNET v1.0
# CONTROLLED REPRODUCIBILITY RERUN
#
# Experiment:
# train4v2_rerun_2026_08
#
# IMPORTANT:
# - Training uses ONLY dataset/train
# - Validation uses ONLY dataset/val
# - dataset/test is NEVER accessed here
# - All experiment outputs are saved in the dedicated experiment folder
# ================================================================

import os
import random
import time
import json

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

import matplotlib.pyplot as plt

from models.plant_cnnv2 import PlantCNN


# ================================================================
# 1. REPRODUCIBILITY
# ================================================================

SEED = 42

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ================================================================
# 2. PATHS
# ================================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

EXPERIMENT_DIR = os.path.join(
    PROJECT_DIR,
    "experiments",
    "train4v2_rerun_2026_08"
)

os.makedirs(EXPERIMENT_DIR, exist_ok=True)


TRAIN_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "train"
)

VAL_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "val"
)

# Deliberately NOT loading dataset/test.
# The independent test set must remain untouched.


# ================================================================
# 3. DEVICE
# ================================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

use_amp = device.type == "cuda"

scaler = GradScaler(
    device.type,
    enabled=use_amp
)


# ================================================================
# 4. EXPERIMENT CONFIGURATION
# ================================================================

BATCH_SIZE = 32
NUM_EPOCHS = 50

INITIAL_LR = 1e-3
WEIGHT_DECAY = 1e-4

LABEL_SMOOTHING = 0.1

EARLY_STOPPING_PATIENCE = 10

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3
SCHEDULER_MIN_LR = 1e-5


# ================================================================
# 5. DATA TRANSFORMS
# ================================================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        224,
        scale=(0.8, 1.0)
    ),

    transforms.ColorJitter(),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ================================================================
# 6. LOAD TRAINING AND VALIDATION DATA
# ================================================================

train_data = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_data = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


# ================================================================
# 7. DATA LOADERS
# ================================================================
# Add explicit DataLoader generator after seed section

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    num_workers=0,
    shuffle=True,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ================================================================
# 8. MODEL
# ================================================================

model = PlantCNN(
    num_classes=len(train_data.classes)
)

model.to(device)


# ================================================================
# 9. MODEL INFORMATION
# ================================================================

x = torch.randn(
    1,
    3,
    224,
    224
).to(device)

with torch.no_grad():
    y = model(x)

print(
    "Model output shape:",
    tuple(y.shape)
)

total_params = sum(
    p.numel()
    for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

model_size_mb = (
    sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )
    / (1024 ** 2)
)


# ================================================================
# 10. LOSS, OPTIMIZER AND SCHEDULER
# ================================================================

criterion = nn.CrossEntropyLoss(
    label_smoothing=LABEL_SMOOTHING
)

optimizer = optim.AdamW(
    model.parameters(),
    lr=INITIAL_LR,
    weight_decay=WEIGHT_DECAY,
    foreach=True
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=SCHEDULER_FACTOR,
    patience=SCHEDULER_PATIENCE,
    min_lr=SCHEDULER_MIN_LR
)


# ================================================================
# 11. TRAINING FUNCTION
# ================================================================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        predicted = outputs.argmax(
            dim=1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    epoch_loss = (
        running_loss /
        len(train_loader)
    )

    epoch_accuracy = (
        100 * correct / total
    )

    return epoch_loss, epoch_accuracy


# ================================================================
# 12. VALIDATION FUNCTION
# ================================================================

def validate(
    model,
    val_loader,
    criterion
):

    model.eval()

    running_loss = 0.0

    correct = 0
    total = 0

    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        with autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            for images, labels in val_loader:

                images = images.to(
                    device,
                    non_blocking=True
                )

                labels = labels.to(
                    device,
                    non_blocking=True
                )

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

                running_loss += loss.item()

                predicted = outputs.argmax(
                    dim=1
                )

                total += labels.size(0)

                correct += (
                    predicted == labels
                ).sum().item()

                actual_labels.extend(
                    labels.cpu().tolist()
                )

                predicted_labels.extend(
                    predicted.cpu().tolist()
                )

    val_loss = (
        running_loss /
        len(val_loader)
    )

    val_accuracy = (
        100 * correct / total
    )

    return (
        val_loss,
        val_accuracy,
        actual_labels,
        predicted_labels
    )


# ================================================================
# 13. SAVE EXPERIMENT CONFIGURATION
# ================================================================

configuration = {

    "experiment": "train4v2_rerun_2026_08",

    "seed": SEED,

    "device": str(device),

    "classes": train_data.classes,

    "training_images": len(train_data),

    "validation_images": len(val_data),

    "test_images_used_during_training": 0,

    "input_size": "224x224",

    "batch_size": BATCH_SIZE,

    "epochs_max": NUM_EPOCHS,

    "initial_learning_rate": INITIAL_LR,

    "optimizer": "AdamW",

    "weight_decay": WEIGHT_DECAY,

    "loss": "CrossEntropyLoss",

    "label_smoothing": LABEL_SMOOTHING,

    "scheduler": "ReduceLROnPlateau",

    "scheduler_mode": "max",

    "scheduler_factor": SCHEDULER_FACTOR,

    "scheduler_patience": SCHEDULER_PATIENCE,

    "scheduler_min_lr": SCHEDULER_MIN_LR,

    "early_stopping_patience":
        EARLY_STOPPING_PATIENCE,

    "augmentation": [
        "RandomResizedCrop(224, scale=(0.8,1.0))",
        "ColorJitter",
        "RandomHorizontalFlip",
        "RandomRotation(15)"
    ],

    "normalization_mean": [
        0.485,
        0.456,
        0.406
    ],

    "normalization_std": [
        0.229,
        0.224,
        0.225
    ],

    "total_parameters": total_params,

    "trainable_parameters": trainable_params,

    "model_size_MB": round(
        model_size_mb,
        4
    )
}


with open(
    os.path.join(
        EXPERIMENT_DIR,
        "experiment_configuration.json"
    ),
    "w"
) as f:

    json.dump(
        configuration,
        f,
        indent=4
    )


# ================================================================
# 14. TRAINING
# ================================================================

print("=" * 70)
print("MAIZELEAFNET v1.0")
print("CONTROLLED TRAINING RERUN")
print("=" * 70)

print(
    f"Experiment directory:\n"
    f"{EXPERIMENT_DIR}"
)

print("-" * 70)

print(
    f"Device              : {device}"
)

print(
    f"Classes              : "
    f"{train_data.classes}"
)

print(
    f"Training images      : "
    f"{len(train_data)}"
)

print(
    f"Validation images    : "
    f"{len(val_data)}"
)

print(
    f"Test images accessed : 0"
)

print(
    f"Batch size           : "
    f"{BATCH_SIZE}"
)

print(
    f"Maximum epochs       : "
    f"{NUM_EPOCHS}"
)

print(
    f"Initial LR            : "
    f"{INITIAL_LR}"
)

print(
    f"Parameters            : "
    f"{total_params:,}"
)

print(
    f"Model size            : "
    f"{model_size_mb:.2f} MB"
)

print("=" * 70)


training_start = time.time()

train_losses = []
val_losses = []

train_accs = []
val_accs = []

best_accuracy = 0.0
best_loss = float("inf")

counter = 0

best_epoch = 0


# ================================================================
# 15. TRAINING LOG
# ================================================================

log_path = os.path.join(
    EXPERIMENT_DIR,
    "training_log.txt"
)

log_file = open(
    log_path,
    "w",
    encoding="utf-8"
)


def log(message=""):

    print(message)

    log_file.write(
        str(message) + "\n"
    )

    log_file.flush()


log("=" * 70)
log("MAIZELEAFNET v1.0")
log("CONTROLLED TRAINING RERUN")
log("=" * 70)

log(
    f"Experiment: train4v2_rerun_2026_08"
)

log(
    f"Device: {device}"
)

log(
    f"Classes: {train_data.classes}"
)

log(
    f"Training images: {len(train_data)}"
)

log(
    f"Validation images: {len(val_data)}"
)

log(
    "Independent test images accessed during training: 0"
)

log(
    f"Batch size: {BATCH_SIZE}"
)

log(
    f"Maximum epochs: {NUM_EPOCHS}"
)

log(
    f"Initial LR: {INITIAL_LR}"
)

log(
    f"Parameters: {total_params:,}"
)

log(
    f"Model size: {model_size_mb:.2f} MB"
)

log("=" * 70)


# ================================================================
# 16. EPOCH LOOP
# ================================================================

for epoch in range(NUM_EPOCHS):

    start_time = time.time()

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    (
        val_loss,
        val_accuracy,
        actual_labels,
        predicted_labels
    ) = validate(
        model,
        val_loader,
        criterion
    )

    train_losses.append(
        train_loss
    )

    val_losses.append(
        val_loss
    )

    train_accs.append(
        train_accuracy
    )

    val_accs.append(
        val_accuracy
    )

    scheduler.step(
        val_accuracy
    )

    current_lr = (
        optimizer
        .param_groups[0]["lr"]
    )

    epoch_time = (
        time.time() -
        start_time
    )

    message = (
        f"Epoch {epoch + 1}/{NUM_EPOCHS} | "
        f"LR: {current_lr:.2e} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.2f}% | "
        f"Time: {epoch_time:.2f}s"
    )

    log(message)

    # ------------------------------------------------------------
    # SAVE BEST MODEL
    # ------------------------------------------------------------

    if (
        val_accuracy > best_accuracy
        or
        (
            val_accuracy == best_accuracy
            and val_loss < best_loss
        )
    ):

        best_accuracy = val_accuracy
        best_loss = val_loss

        best_epoch = epoch + 1

        counter = 0

        checkpoint = {

            "experiment":
                "train4v2_rerun_2026_08",

            "seed":
                SEED,

            "epoch":
                epoch + 1,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "scaler_state_dict":
                scaler.state_dict(),

            "accuracy":
                val_accuracy,

            "loss":
                val_loss,

            "classes":
                train_data.classes,

            "parameters":
                total_params,

            "trainable_parameters":
                trainable_params,

            "model_size_MB":
                model_size_mb
        }

        torch.save(
            checkpoint,
            os.path.join(
                EXPERIMENT_DIR,
                "best_model.pth"
            )
        )

        log(
            f"BEST MODEL SAVED "
            f"(Epoch {epoch + 1})"
        )

    else:

        counter += 1

    # ------------------------------------------------------------
    # EARLY STOPPING
    # ------------------------------------------------------------

    if counter >= EARLY_STOPPING_PATIENCE:

        log(
            "Early stopping triggered."
        )

        break


# ================================================================
# 17. TRAINING COMPLETION
# ================================================================

total_training_time = (
    time.time() -
    training_start
)

epochs_completed = epoch + 1

average_epoch_time = (
    total_training_time /
    epochs_completed
)


log("")
log("=" * 70)
log("TRAINING COMPLETE")
log("=" * 70)

log(
    f"Epochs completed       : "
    f"{epochs_completed}"
)

log(
    f"Best epoch             : "
    f"{best_epoch}"
)

log(
    f"Best validation acc    : "
    f"{best_accuracy:.2f}%"
)

log(
    f"Best validation loss   : "
    f"{best_loss:.4f}"
)

log(
    f"Final validation acc   : "
    f"{val_accuracy:.2f}%"
)

log(
    f"Final validation loss  : "
    f"{val_loss:.4f}"
)

log(
    f"Total training time    : "
    f"{total_training_time / 60:.2f} minutes"
)

log(
    f"Average epoch time     : "
    f"{average_epoch_time:.2f} seconds"
)

log(
    f"Model parameters       : "
    f"{total_params:,}"
)

log(
    f"Model size             : "
    f"{model_size_mb:.2f} MB"
)

log(
    "Independent test used  : NO"
)

log("=" * 70)


# ================================================================
# 18. SAVE TRAINING HISTORY
# ================================================================

history = {

    "train_loss":
        train_losses,

    "val_loss":
        val_losses,

    "train_acc":
        train_accs,

    "val_acc":
        val_accs,

    "epochs":
        epochs_completed,

    "best_epoch":
        best_epoch,

    "best_val_accuracy":
        best_accuracy,

    "best_val_loss":
        best_loss,

    "seed":
        SEED
}


torch.save(
    history,
    os.path.join(
        EXPERIMENT_DIR,
        "training_history.pth"
    )
)


# ================================================================
# 19. SAVE LAST CHECKPOINT
# ================================================================

last_checkpoint = {

    "experiment":
        "train4v2_rerun_2026_08",

    "seed":
        SEED,

    "epoch":
        epochs_completed,

    "model_state_dict":
        model.state_dict(),

    "optimizer_state_dict":
        optimizer.state_dict(),

    "scheduler_state_dict":
        scheduler.state_dict(),

    "scaler_state_dict":
        scaler.state_dict(),

    "classes":
        train_data.classes
}


torch.save(
    last_checkpoint,
    os.path.join(
        EXPERIMENT_DIR,
        "last_checkpoint.pth"
    )
)


# ================================================================
# 20. TRAINING CURVES
# ================================================================

plt.figure(
    figsize=(12, 5)
)

plt.subplot(1, 2, 1)

plt.plot(
    train_losses,
    label="Train Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.title(
    "MaizeLeafNet Training and Validation Loss"
)


plt.subplot(1, 2, 2)

plt.plot(
    train_accs,
    label="Train Accuracy"
)

plt.plot(
    val_accs,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.legend()

plt.title(
    "MaizeLeafNet Training and Validation Accuracy"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        EXPERIMENT_DIR,
        "training_curves.png"
    ),
    dpi=400
)

plt.close()


# ================================================================
# 21. LOAD BEST CHECKPOINT
# ================================================================

best_checkpoint = torch.load(
    os.path.join(
        EXPERIMENT_DIR,
        "best_model.pth"
    ),
    map_location=device,
    weights_only=False
)

model.load_state_dict(
    best_checkpoint[
        "model_state_dict"
    ]
)

model.eval()


# ================================================================
# 22. FINAL VALIDATION OF BEST CHECKPOINT
# ================================================================

(
    final_val_loss,
    final_val_accuracy,
    actual_labels,
    predicted_labels
) = validate(
    model,
    val_loader,
    criterion
)


# ================================================================
# 23. CONFUSION MATRIX
# ================================================================

cm = confusion_matrix(
    actual_labels,
    predicted_labels
)


np.savetxt(
    os.path.join(
        EXPERIMENT_DIR,
        "validation_confusion_matrix.csv"
    ),
    cm,
    delimiter=",",
    fmt="%d"
)


fig, ax = plt.subplots(
    figsize=(8, 8)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=train_data.classes
)

disp.plot(
    cmap="Blues",
    ax=ax,
    xticks_rotation=45
)

ax.set_title(
    "MaizeLeafNet Validation Confusion Matrix"
)

fig.savefig(
    os.path.join(
        EXPERIMENT_DIR,
        "validation_confusion_matrix.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ================================================================
# 24. CLASSIFICATION REPORT
# ================================================================

report = classification_report(
    actual_labels,
    predicted_labels,
    target_names=train_data.classes,
    zero_division=0
)

with open(
    os.path.join(
        EXPERIMENT_DIR,
        "validation_classification_report.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(report)

    f.write("\n\n")

    f.write(
        f"Validation Accuracy: "
        f"{final_val_accuracy:.4f}%\n"
    )

    f.write(
        f"Validation Error Rate: "
        f"{100 - final_val_accuracy:.4f}%\n"
    )

    f.write(
        f"Best Epoch: "
        f"{best_checkpoint['epoch']}\n"
    )

    f.write(
        f"Best Validation Accuracy: "
        f"{best_checkpoint['accuracy']:.4f}%\n"
    )

    f.write(
        f"Best Validation Loss: "
        f"{best_checkpoint['loss']:.6f}\n"
    )


# ================================================================
# 25. FINAL SUMMARY
# ================================================================

log_file.close()


print("")
print("=" * 70)
print("EXPERIMENT FINISHED SUCCESSFULLY")
print("=" * 70)

print(
    f"Best validation accuracy: "
    f"{best_checkpoint['accuracy']:.2f}%"
)

print(
    f"Best epoch: "
    f"{best_checkpoint['epoch']}"
)

print(
    f"Model parameters: "
    f"{total_params:,}"
)

print(
    f"Model size: "
    f"{model_size_mb:.2f} MB"
)

print("")
print(
    "IMPORTANT:"
)

print(
    "The independent TEST dataset was NOT used."
)

print(
    "The best checkpoint is frozen for subsequent "
    "independent testing."
)

print("")
print(
    f"Results directory:\n"
    f"{EXPERIMENT_DIR}"
)

print("=" * 70)