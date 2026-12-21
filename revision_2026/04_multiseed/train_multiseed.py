"""
R4 — MULTI-SEED ROBUSTNESS EXPERIMENT
MaizeLeafNet Reviewer Revision

Purpose:
    Evaluate the robustness of the PlantCNN validation performance
    across multiple random seeds.

IMPORTANT:
    - The authoritative seed-42 result is already available and
      is incorporated as a locked reference result.
    - New training runs are performed for seeds 123 and 2026.
    - The independent test set is NOT used.
    - models/plant_cnnv2.py is NOT modified.
    - The authoritative checkpoint is NOT modified.
    - Dataset files are NOT modified.
    - Training can be paused and resumed across sessions.
    - Checkpoints are saved after completed epochs.
    - Session training limit is approximately 2 hours.
    - The 2-hour limit does NOT change the experimental
      training protocol or maximum number of epochs.
"""

from pathlib import Path
import sys
import json
import random
import copy
import time
import statistics

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

R4_ROOT = (
    PROJECT_ROOT
    / "revision_2026"
    / "04_multiseed"
)

OUTPUT_DIR = (
    R4_ROOT
    / "results"
)


# ============================================================
# IMPORT PATH
# ============================================================

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.plant_cnnv2 import PlantCNN


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

# Existing authoritative result
AUTHORITATIVE_SEED = 42

# New seeds
NEW_SEEDS = [
    123,
    2026
]

ALL_SEEDS = [
    42,
    123,
    2026
]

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
# SESSION CONFIGURATION
# ============================================================

# Approximately two hours per session.
# The script always finishes the current epoch before stopping.
SESSION_LIMIT_SECONDS = 2 * 60 * 60


# ============================================================
# AUTHORITATIVE SEED-42 RESULT
# ============================================================

AUTHORITATIVE_RESULT = {

    "seed": 42,

    "best_epoch": 35,

    "best_validation_accuracy": 0.912560,

    "best_validation_loss": 0.530153,

    "training_images": 2927,

    "validation_images": 629,

    "test_images_used": 0,

    "source":
        "train4v2_rerun_2026_08",

    "status":
        "locked_authoritative_result"
}


# ============================================================
# DATA PATHS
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
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    torch.manual_seed(seed)

    random.seed(seed)

    np.random.seed(seed)

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


# ============================================================
# CAPTURE RANDOM STATES
# ============================================================

def get_random_states():

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state()
    }


def restore_random_states(states):

    random.setstate(
        states["python"]
    )

    np.random.set_state(
        states["numpy"]
    )

    torch.set_rng_state(
        states["torch"]
    )


# ============================================================
# DATA TRANSFORMS
# ============================================================

def create_train_transform():

    return transforms.Compose([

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


def create_val_transform():

    return transforms.Compose([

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
# DATA LOADERS
# ============================================================

def create_data_loaders(seed):

    train_dataset = datasets.ImageFolder(
        TRAIN_DIR,
        transform=create_train_transform()
    )

    val_dataset = datasets.ImageFolder(
        VAL_DIR,
        transform=create_val_transform()
    )

    train_generator = torch.Generator()

    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=train_generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        train_generator
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model,
    criterion,
    val_loader
):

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

            predictions = (
                outputs.argmax(dim=1)
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = (
        running_loss / total
    )

    accuracy = (
        correct / total
    )

    return (
        average_loss,
        accuracy
    )


# ============================================================
# CHECKPOINT PATH
# ============================================================

def get_checkpoint_path(seed):

    return (
        OUTPUT_DIR
        / f"resume_checkpoint_seed_{seed}.pth"
    )


# ============================================================
# SAVE RESUMABLE CHECKPOINT
# ============================================================

def save_resume_checkpoint(
    seed,
    epoch,
    model,
    optimizer,
    scheduler,
    best_accuracy,
    best_loss,
    best_epoch,
    best_state,
    epochs_without_improvement,
    history,
    train_generator
):

    checkpoint = {

        "seed":
            int(seed),

        "completed_epoch":
            int(epoch),

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "best_accuracy":
            float(best_accuracy),

        "best_loss":
            float(best_loss),

        "best_epoch":
            int(best_epoch),

        "best_state":
            best_state,

        "epochs_without_improvement":
            int(
                epochs_without_improvement
            ),

        "history":
            history,

        "train_generator_state":
            train_generator.get_state(),

        "random_states":
            get_random_states()
    }

    checkpoint_path = get_checkpoint_path(
        seed
    )

    torch.save(
        checkpoint,
        checkpoint_path
    )

    return checkpoint_path


# ============================================================
# LOAD RESUMABLE CHECKPOINT
# ============================================================

def load_resume_checkpoint(
    seed,
    model,
    optimizer,
    scheduler,
    train_generator
):

    checkpoint_path = get_checkpoint_path(
        seed
    )

    if not checkpoint_path.exists():

        return None

    print("\n")
    print("=" * 70)
    print(
        f"RESUMING SEED {seed}"
    )
    print("=" * 70)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    optimizer.load_state_dict(
        checkpoint[
            "optimizer_state_dict"
        ]
    )

    scheduler.load_state_dict(
        checkpoint[
            "scheduler_state_dict"
        ]
    )

    train_generator.set_state(
        checkpoint[
            "train_generator_state"
        ]
    )

    restore_random_states(
        checkpoint[
            "random_states"
        ]
    )

    print(
        f"Resuming after completed epoch: "
        f"{checkpoint['completed_epoch']}"
    )

    print(
        f"Best epoch so far: "
        f"{checkpoint['best_epoch']}"
    )

    print(
        f"Best validation accuracy so far: "
        f"{checkpoint['best_accuracy'] * 100:.4f}%"
    )

    print(
        f"Best validation loss so far: "
        f"{checkpoint['best_loss']:.6f}"
    )

    return checkpoint


# ============================================================
# TRAIN ONE SEED
# ============================================================

def train_seed(seed):

    print("\n")
    print("=" * 70)
    print(
        f"R4 — TRAINING SEED {seed}"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Initial seed setup
    # --------------------------------------------------------

    set_seed(seed)

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        train_generator
    ) = create_data_loaders(seed)

    model = PlantCNN(
        num_classes=NUM_CLASSES
    )

    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=SCHEDULER_FACTOR,
            patience=SCHEDULER_PATIENCE,
            min_lr=MIN_LR
        )
    )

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
        f"Training images: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation images: "
        f"{len(val_dataset)}"
    )

    print(
        f"Parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Session limit: "
        f"{SESSION_LIMIT_SECONDS / 3600:.1f} hours"
    )

    # --------------------------------------------------------
    # Default fresh-training state
    # --------------------------------------------------------

    start_epoch = 1

    best_accuracy = -1.0

    best_loss = float("inf")

    best_epoch = 0

    best_state = None

    epochs_without_improvement = 0

    history = []

    # --------------------------------------------------------
    # Resume if checkpoint exists
    # --------------------------------------------------------

    checkpoint = load_resume_checkpoint(
        seed,
        model,
        optimizer,
        scheduler,
        train_generator
    )

    if checkpoint is not None:

        start_epoch = (
            checkpoint[
                "completed_epoch"
            ] + 1
        )

        best_accuracy = (
            checkpoint[
                "best_accuracy"
            ]
        )

        best_loss = (
            checkpoint[
                "best_loss"
            ]
        )

        best_epoch = (
            checkpoint[
                "best_epoch"
            ]
        )

        best_state = (
            checkpoint[
                "best_state"
            ]
        )

        epochs_without_improvement = (
            checkpoint[
                "epochs_without_improvement"
            ]
        )

        history = (
            checkpoint[
                "history"
            ]
        )

        # If early stopping had already been reached,
        # the seed should not be trained further.
        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                "\nEarly stopping had already "
                "been reached in the previous session."
            )

            print(
                "Finalizing this seed."
            )

            return finalize_seed_result(
                seed,
                model,
                train_dataset,
                val_dataset,
                total_parameters,
                trainable_parameters,
                best_accuracy,
                best_loss,
                best_epoch,
                best_state,
                history
            )

    # --------------------------------------------------------
    # Session timer
    # --------------------------------------------------------

    session_start = time.perf_counter()

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(
        start_epoch,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.perf_counter()

        model.train()

        running_loss = 0.0

        correct = 0

        total = 0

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

        train_loss = (
            running_loss / total
        )

        train_accuracy = (
            correct / total
        )

        val_loss, val_accuracy = evaluate(
            model,
            criterion,
            val_loader
        )

        scheduler.step(
            val_accuracy
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # IMPORTANT:
        # Epoch timing ends here, before checkpoint saving.
        epoch_time = (
            time.perf_counter()
            - epoch_start
        )

        record = {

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
                float(current_lr)
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Time: {epoch_time:.2f}s | "
            f"Train Loss: {train_loss:.6f} | "
            f"Train Acc: {train_accuracy * 100:.4f}% | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val Acc: {val_accuracy * 100:.4f}% | "
            f"LR: {current_lr:.7f}"
        )

        # ----------------------------------------------------
        # Best checkpoint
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

            best_accuracy = val_accuracy

            best_loss = val_loss

            best_epoch = epoch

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
        # Save checkpoint after EVERY completed epoch
        # ----------------------------------------------------

        checkpoint_path = (
            save_resume_checkpoint(
                seed,
                epoch,
                model,
                optimizer,
                scheduler,
                best_accuracy,
                best_loss,
                best_epoch,
                best_state,
                epochs_without_improvement,
                history,
                train_generator
            )
        )

        print(
            f"  -> Resume checkpoint saved"
        )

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

            return finalize_seed_result(
                seed,
                model,
                train_dataset,
                val_dataset,
                total_parameters,
                trainable_parameters,
                best_accuracy,
                best_loss,
                best_epoch,
                best_state,
                history
            )

        # ----------------------------------------------------
        # Maximum epoch reached
        # ----------------------------------------------------

        if epoch >= MAX_EPOCHS:

            print(
                "\nMaximum number of epochs reached."
            )

            return finalize_seed_result(
                seed,
                model,
                train_dataset,
                val_dataset,
                total_parameters,
                trainable_parameters,
                best_accuracy,
                best_loss,
                best_epoch,
                best_state,
                history
            )

        # ----------------------------------------------------
        # Session time check
        #
        # This happens ONLY after a complete epoch.
        # ----------------------------------------------------

        session_elapsed = (
            time.perf_counter()
            - session_start
        )

        if (
            session_elapsed
            >= SESSION_LIMIT_SECONDS
        ):

            print(
                "\n"
                + "=" * 70
            )

            print(
                f"R4 SESSION TIME LIMIT REACHED "
                f"FOR SEED {seed}"
            )

            print(
                f"Session elapsed: "
                f"{session_elapsed / 3600:.2f} hours"
            )

            print(
                f"Completed through epoch: "
                f"{epoch}"
            )

            print(
                "Training will stop safely."
            )

            print(
                "Run the same script again to resume."
            )

            print(
                "=" * 70
            )

            return None

    return None


# ============================================================
# FINALIZE COMPLETED SEED
# ============================================================

def finalize_seed_result(
    seed,
    model,
    train_dataset,
    val_dataset,
    total_parameters,
    trainable_parameters,
    best_accuracy,
    best_loss,
    best_epoch,
    best_state,
    history
):

    if best_state is None:

        raise RuntimeError(
            f"No best model recorded for seed {seed}."
        )

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    checkpoint_path = (
        OUTPUT_DIR
        / f"best_model_seed_{seed}.pth"
    )

    torch.save(
        best_state,
        checkpoint_path
    )

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------

    history_path = (
        OUTPUT_DIR
        / f"training_history_seed_{seed}.json"
    )

    with history_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Timing statistics
    # --------------------------------------------------------

    epoch_times = [
        item[
            "epoch_time_seconds"
        ]
        for item in history
    ]

    average_epoch_time = (
        sum(epoch_times)
        / len(epoch_times)
    )

    total_training_time = sum(
        epoch_times
    )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    result = {

        "seed":
            int(seed),

        "status":
            "completed",

        "best_epoch":
            int(best_epoch),

        "best_validation_accuracy":
            float(best_accuracy),

        "best_validation_loss":
            float(best_loss),

        "training_images":
            int(len(train_dataset)),

        "validation_images":
            int(len(val_dataset)),

        "test_images_used":
            0,

        "epochs_completed":
            len(history),

        "average_epoch_time_seconds":
            float(
                average_epoch_time
            ),

        "total_training_time_seconds":
            float(
                total_training_time
            ),

        "total_parameters":
            int(total_parameters),

        "trainable_parameters":
            int(trainable_parameters),

        "checkpoint":
            str(
                checkpoint_path.relative_to(
                    PROJECT_ROOT
                )
            ),

        "history":
            str(
                history_path.relative_to(
                    PROJECT_ROOT
                )
            )
    }

    result_path = (
        OUTPUT_DIR
        / f"seed_{seed}_result.json"
    )

    with result_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Remove resumable checkpoint because the seed is finished
    # --------------------------------------------------------

    resume_path = get_checkpoint_path(
        seed
    )

    if resume_path.exists():

        resume_path.unlink()

    # --------------------------------------------------------
    # Final console output
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print(
        f"SEED {seed} COMPLETED"
    )
    print("=" * 70)

    print(
        f"Best epoch: {best_epoch}"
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
        f"Epochs completed: "
        f"{len(history)}"
    )

    print(
        f"Average epoch time: "
        f"{average_epoch_time:.2f}s"
    )

    print(
        f"Total epoch training time: "
        f"{total_training_time:.2f}s"
    )

    print(
        f"Result saved to: "
        f"{result_path.relative_to(PROJECT_ROOT)}"
    )

    print("=" * 70)

    return result


# ============================================================
# BUILD MULTI-SEED SUMMARY
# ============================================================

def build_summary(results):

    all_results = [
        AUTHORITATIVE_RESULT
    ] + results

    accuracies = [
        item[
            "best_validation_accuracy"
        ]
        for item in all_results
    ]

    losses = [
        item[
            "best_validation_loss"
        ]
        for item in all_results
    ]

    mean_accuracy = statistics.mean(
        accuracies
    )

    std_accuracy = (
        statistics.stdev(
            accuracies
        )
        if len(accuracies) > 1
        else 0.0
    )

    min_accuracy = min(
        accuracies
    )

    max_accuracy = max(
        accuracies
    )

    mean_loss = statistics.mean(
        losses
    )

    summary = {

        "experiment":
            "R4_multi_seed_robustness",

        "seeds":
            ALL_SEEDS,

        "authoritative_seed":
            AUTHORITATIVE_SEED,

        "new_training_seeds":
            NEW_SEEDS,

        "training_images":
            2927,

        "validation_images":
            629,

        "test_images_used":
            0,

        "mean_best_validation_accuracy":
            float(
                mean_accuracy
            ),

        "std_best_validation_accuracy":
            float(
                std_accuracy
            ),

        "minimum_best_validation_accuracy":
            float(
                min_accuracy
            ),

        "maximum_best_validation_accuracy":
            float(
                max_accuracy
            ),

        "mean_best_validation_loss":
            float(
                mean_loss
            ),

        "results":
            all_results,

        "dataset_modified":
            False,

        "authoritative_model_modified":
            False,

        "authoritative_checkpoint_modified":
            False,

        "independent_test_evaluation":
            False
    }

    summary_path = (
        OUTPUT_DIR
        / "multiseed_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "R4 — MULTI-SEED ROBUSTNESS"
    )
    print(
        "MaizeLeafNet Reviewer Revision"
    )
    print("=" * 70)

    print("\nIMPORTANT:")

    print(
        "Seed 42 uses the locked authoritative result."
    )

    print(
        "New training will be performed for seeds:"
    )

    for seed in NEW_SEEDS:

        print(
            f"  - {seed}"
        )

    print(
        "\nSession limit:"
    )

    print(
        f"  Approximately "
        f"{SESSION_LIMIT_SECONDS / 3600:.1f} hours"
    )

    print(
        "\nTraining stops only after a completed epoch."
    )

    print(
        "The same script can be run again to resume."
    )

    print(
        "\nIndependent test set will NOT be used."
    )

    print(
        "Dataset will NOT be modified."
    )

    print(
        "Authoritative checkpoint will NOT be modified."
    )

    results = []

    for seed in NEW_SEEDS:

        result_path = (
            OUTPUT_DIR
            / f"seed_{seed}_result.json"
        )

        # ----------------------------------------------------
        # Completed result protection
        # ----------------------------------------------------

        if result_path.exists():

            print(
                "\n" + "=" * 70
            )

            print(
                f"Seed {seed} already has a "
                "completed result."
            )

            print(
                "Skipping this seed."
            )

            with result_path.open(
                "r",
                encoding="utf-8"
            ) as file:

                existing_result = json.load(
                    file
                )

            results.append(
                existing_result
            )

            continue

        result = train_seed(seed)

        # ----------------------------------------------------
        # If session limit was reached,
        # stop the overall program.
        # ----------------------------------------------------

        if result is None:

            print(
                "\n"
                + "=" * 70
            )

            print(
                "R4 SESSION PAUSED"
            )

            print(
                "A resumable checkpoint has been saved."
            )

            print(
                "Run this same script again to continue."
            )

            print(
                "=" * 70
            )

            return

        results.append(result)

    # --------------------------------------------------------
    # Build final summary only when both new seeds finish
    # --------------------------------------------------------

    summary = build_summary(
        results
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "R4 MULTI-SEED SUMMARY"
    )

    print("=" * 70)

    print(
        "\nValidation performance:"
    )

    for result in summary["results"]:

        print(
            f"  Seed {result['seed']}: "
            f"{result['best_validation_accuracy'] * 100:.4f}%"
        )

    print(
        "\nMean best validation accuracy: "
        f"{summary['mean_best_validation_accuracy'] * 100:.4f}%"
    )

    print(
        "Standard deviation: "
        f"{summary['std_best_validation_accuracy'] * 100:.4f} percentage points"
    )

    print(
        "Minimum: "
        f"{summary['minimum_best_validation_accuracy'] * 100:.4f}%"
    )

    print(
        "Maximum: "
        f"{summary['maximum_best_validation_accuracy'] * 100:.4f}%"
    )

    print(
        "\nIndependent test evaluation: "
        "NOT PERFORMED"
    )

    print(
        "Dataset modification: NONE"
    )

    print(
        "Authoritative checkpoint modified: NO"
    )

    summary_relative_path = (
            OUTPUT_DIR / "multiseed_summary.json"
    ).relative_to(PROJECT_ROOT)

    print(
        "\nSummary saved to:"
    )

    print(
        f"  {summary_relative_path}"
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()