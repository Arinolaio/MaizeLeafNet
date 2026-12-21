"""
R2 — Baseline Computational Profiling
MaizeLeafNet reviewer revision

Purpose:
    Profile the authoritative MaizeLeafNet checkpoint without
    retraining or modifying the model or dataset.

Architecture:
    models/plant_cnnv2.py

Checkpoint:
    train4v2_rerun_2026_08/best_model.pth

Input:
    224 x 224 RGB

IMPORTANT:
    This script is READ-ONLY.
    It does not modify the dataset, architecture file,
    checkpoint, or training results.
"""

from pathlib import Path
import json
import time
import os
import tempfile
import sys

import torch
from PIL import Image
from torchvision import transforms

# Add the project root to Python's import path so that
# models.plant_cnnv2 can be imported when this script is
# executed from the revision folder.
# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    PROJECT_ROOT
    / "train4v2_rerun_2026_08"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "revision_2026"
    / "02_baseline_profiling"
    / "results"
)

RESULT_FILE = (
    OUTPUT_DIR
    / "baseline_profile.json"
)

NUM_CLASSES = 4
INPUT_SIZE = 224

WARMUP_RUNS = 20
TIMED_RUNS = 100

DEVICE = torch.device("cpu")


# ============================================================
# IMPORT AUTHORITATIVE MODEL ARCHITECTURE
# ============================================================


if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.plant_cnnv2 import PlantCNN

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "train4v2_rerun_2026_08"
    / "best_model.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "revision_2026"
    / "02_baseline_profiling"
    / "results"
)

RESULT_FILE = (
    OUTPUT_DIR
    / "baseline_profile.json"
)

NUM_CLASSES = 4
INPUT_SIZE = 224

# Number of warm-up runs before timing.
WARMUP_RUNS = 20

# Number of timed inference runs.
TIMED_RUNS = 100

# Use CPU deliberately because the authoritative experiment
# was performed on CPU.
DEVICE = torch.device("cpu")


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (INPUT_SIZE, INPUT_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ============================================================
# FUNCTIONS
# ============================================================

def count_parameters(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return int(total), int(trainable)


def calculate_state_dict_size(model):

    """
    Calculate the serialized state_dict size in bytes
    without modifying the original checkpoint.
    """

    with tempfile.NamedTemporaryFile(
        suffix=".pth",
        delete=False
    ) as temp:

        temp_path = Path(temp.name)

    try:

        torch.save(
            model.state_dict(),
            temp_path
        )

        size_bytes = temp_path.stat().st_size

    finally:

        if temp_path.exists():
            temp_path.unlink()

    return int(size_bytes)


def calculate_checkpoint_size():

    return int(
        CHECKPOINT.stat().st_size
    )


def load_model():

    if not CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT}"
        )

    model = PlantCNN(
        num_classes=NUM_CLASSES
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE
    )

    # --------------------------------------------------------
    # Support both common checkpoint formats:
    #
    # 1. Raw state_dict
    # 2. Dictionary containing model_state_dict
    # --------------------------------------------------------

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint[
                "state_dict"
            ]

        else:

            # Assume the dictionary itself is a state_dict.
            state_dict = checkpoint

    else:

        raise TypeError(
            "Unsupported checkpoint format."
        )

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)

    model.eval()

    return model


def create_test_input():

    """
    Create a deterministic synthetic input.

    No dataset image is used for timing.
    """

    torch.manual_seed(42)

    return torch.randn(
        1,
        3,
        INPUT_SIZE,
        INPUT_SIZE,
        device=DEVICE
    )


def benchmark_inference(model, input_tensor):

    print("\nRunning warm-up inference...")

    with torch.inference_mode():

        for _ in range(WARMUP_RUNS):

            _ = model(
                input_tensor
            )

    print(
        f"Warm-up complete: "
        f"{WARMUP_RUNS} runs"
    )

    print(
        f"\nRunning {TIMED_RUNS} timed "
        f"CPU inference runs..."
    )

    timings_ms = []

    with torch.inference_mode():

        for run in range(TIMED_RUNS):

            start = time.perf_counter()

            _ = model(
                input_tensor
            )

            end = time.perf_counter()

            elapsed_ms = (
                end - start
            ) * 1000.0

            timings_ms.append(
                elapsed_ms
            )

    timings_ms.sort()

    mean_ms = (
        sum(timings_ms)
        / len(timings_ms)
    )

    median_ms = timings_ms[
        len(timings_ms) // 2
    ]

    minimum_ms = min(
        timings_ms
    )

    maximum_ms = max(
        timings_ms
    )

    # Population standard deviation.
    variance = sum(
        (
            value - mean_ms
        ) ** 2
        for value in timings_ms
    ) / len(timings_ms)

    std_ms = variance ** 0.5

    throughput = (
        1000.0 / mean_ms
    )

    return {
        "timed_runs": TIMED_RUNS,
        "warmup_runs": WARMUP_RUNS,
        "mean_ms": float(mean_ms),
        "median_ms": float(median_ms),
        "std_ms": float(std_ms),
        "minimum_ms": float(minimum_ms),
        "maximum_ms": float(maximum_ms),
        "images_per_second": float(
            throughput
        ),
    }


def main():

    print("=" * 70)
    print("R2 — BASELINE COMPUTATIONAL PROFILING")
    print("MaizeLeafNet Reviewer Revision")
    print("=" * 70)

    print(
        "\nIMPORTANT: READ-ONLY PROFILING"
    )

    print(
        f"\nProject root:\n"
        f"{PROJECT_ROOT}"
    )

    print(
        f"\nCheckpoint:\n"
        f"{CHECKPOINT}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print("\nLoading PlantCNN...")

    model = load_model()

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------

    total_parameters, trainable_parameters = (
        count_parameters(model)
    )

    non_trainable_parameters = (
        total_parameters
        - trainable_parameters
    )

    # --------------------------------------------------------
    # Model sizes
    # --------------------------------------------------------

    state_dict_size_bytes = (
        calculate_state_dict_size(model)
    )

    checkpoint_size_bytes = (
        calculate_checkpoint_size()
    )

    # Decimal MB
    state_dict_size_mb = (
        state_dict_size_bytes
        / (1024 ** 2)
    )

    checkpoint_size_mb = (
        checkpoint_size_bytes
        / (1024 ** 2)
    )

    # --------------------------------------------------------
    # Synthetic input
    # --------------------------------------------------------

    input_tensor = create_test_input()

    # --------------------------------------------------------
    # Inference benchmark
    # --------------------------------------------------------

    benchmark = benchmark_inference(
        model,
        input_tensor
    )

    # --------------------------------------------------------
    # Model output verification
    # --------------------------------------------------------

    with torch.inference_mode():

        output = model(
            input_tensor
        )

    output_shape = list(
        output.shape
    )

    # --------------------------------------------------------
    # CPU information
    # --------------------------------------------------------

    cpu_count = os.cpu_count()

    # --------------------------------------------------------
    # Build result
    # --------------------------------------------------------

    results = {

        "experiment":
            "R2_baseline_computational_profiling",

        "date":
            "2026-08-25",

        "authoritative_experiment":
            "train4v2_rerun_2026_08",

        "checkpoint":
            str(
                CHECKPOINT.relative_to(
                    PROJECT_ROOT
                )
            ),

        "architecture":
            "models.plant_cnnv2.PlantCNN",

        "device":
            str(DEVICE),

        "input_size":
            f"{INPUT_SIZE}x{INPUT_SIZE}",

        "input_channels":
            3,

        "num_classes":
            NUM_CLASSES,

        "parameters": {

            "total":
                total_parameters,

            "trainable":
                trainable_parameters,

            "non_trainable":
                non_trainable_parameters,
        },

        "model_storage": {

            "state_dict_bytes":
                state_dict_size_bytes,

            "state_dict_mb":
                float(
                    state_dict_size_mb
                ),

            "checkpoint_bytes":
                checkpoint_size_bytes,

            "checkpoint_mb":
                float(
                    checkpoint_size_mb
                ),
        },

        "cpu": {

            "logical_cpu_count":
                cpu_count,
        },

        "inference": benchmark,

        "output_verification": {

            "output_shape":
                output_shape,

        },

        "read_only":
            True,

        "dataset_modified":
            False,

        "training_performed":
            False,
    }

    # --------------------------------------------------------
    # Save result
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with RESULT_FILE.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("R2 RESULTS")
    print("=" * 70)

    print("\nMODEL PARAMETERS")

    print(
        f"  Total parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"  Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        f"  Non-trainable parameters: "
        f"{non_trainable_parameters:,}"
    )

    print("\nMODEL STORAGE")

    print(
        f"  State dict: "
        f"{state_dict_size_mb:.4f} MB"
    )

    print(
        f"  Checkpoint file: "
        f"{checkpoint_size_mb:.4f} MB"
    )

    print("\nINPUT / OUTPUT")

    print(
        f"  Input: "
        f"{INPUT_SIZE} x {INPUT_SIZE} RGB"
    )

    print(
        f"  Output shape: "
        f"{output_shape}"
    )

    print("\nCPU")

    print(
        f"  Logical CPUs visible: "
        f"{cpu_count}"
    )

    print("\nINFERENCE LATENCY")

    print(
        f"  Warm-up runs: "
        f"{WARMUP_RUNS}"
    )

    print(
        f"  Timed runs: "
        f"{TIMED_RUNS}"
    )

    print(
        f"  Mean: "
        f"{benchmark['mean_ms']:.4f} ms"
    )

    print(
        f"  Median: "
        f"{benchmark['median_ms']:.4f} ms"
    )

    print(
        f"  Std. deviation: "
        f"{benchmark['std_ms']:.4f} ms"
    )

    print(
        f"  Minimum: "
        f"{benchmark['minimum_ms']:.4f} ms"
    )

    print(
        f"  Maximum: "
        f"{benchmark['maximum_ms']:.4f} ms"
    )

    print(
        f"  Throughput: "
        f"{benchmark['images_per_second']:.4f} "
        f"images/s"
    )

    print("\nRESULT FILE")

    print(
        f"  {RESULT_FILE.relative_to(PROJECT_ROOT)}"
    )

    print("\nDataset modification: NONE")
    print("Training performed: NONE")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()