"""
Read-only analytical MAC/FLOP and parameter-count report for MaizeLeafNet
and four torchvision benchmark architectures.

What this script does:
- Instantiates architectures with weights=None (no checkpoint or pretrained
  weights are loaded).
- Replaces classifier heads with four output classes, matching this study.
- Performs one dummy forward pass at 224 x 224 to count Conv2d and Linear
  multiply-accumulate operations (MACs).
- Reports FLOPs as 2 x MACs.
- Reports parameter counts.
- Writes CSV and JSON reports beside this script.

What it does NOT do:
- No training, optimizer, dataset access, checkpoint loading, or inference
  on study images.
- No measured latency, peak memory, energy, or data-preprocessing cost.
- BatchNorm, activations, pooling, and other non-Conv/Linear operations are
  excluded from the MAC/FLOP total.

Run from the project's Python environment:
    python audit_model_macs_flops.py
"""

from __future__ import annotations

import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torchvision import models


INPUT_SIZE = 224
NUM_CLASSES = 4
DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------
# MaizeLeafNet architecture reconstructed from the documented model
# specification. Parameter-count assertion below checks the reconstruction
# against the authoritative count (1,255,716).
# ---------------------------------------------------------------------

class MaizeConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        return self.layers(x)


class MaizeLeafNet(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            MaizeConvBlock(3, 32, 0.10),
            MaizeConvBlock(32, 64, 0.10),
            MaizeConvBlock(64, 128, 0.15),
            MaizeConvBlock(128, 256, 0.20),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Dropout(0.50),
            nn.Linear(256, 64),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_models():
    """Create architecture-only models; no pretrained weights/checkpoints."""
    result = {}

    result["MaizeLeafNet"] = MaizeLeafNet(num_classes=NUM_CLASSES)

    mobilenet = models.mobilenet_v3_small(weights=None)
    mobilenet.classifier[-1] = nn.Linear(
        mobilenet.classifier[-1].in_features, NUM_CLASSES
    )
    result["MobileNetV3-Small"] = mobilenet

    efficientnet = models.efficientnet_b0(weights=None)
    efficientnet.classifier[-1] = nn.Linear(
        efficientnet.classifier[-1].in_features, NUM_CLASSES
    )
    result["EfficientNet-B0"] = efficientnet

    shufflenet = models.shufflenet_v2_x1_0(weights=None)
    shufflenet.fc = nn.Linear(shufflenet.fc.in_features, NUM_CLASSES)
    result["ShuffleNetV2-1.0x"] = shufflenet

    squeezenet = models.squeezenet1_1(weights=None)
    squeezenet.classifier[1] = nn.Conv2d(
        512, NUM_CLASSES, kernel_size=1
    )
    squeezenet.num_classes = NUM_CLASSES
    result["SqueezeNet-1.1"] = squeezenet

    return result


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def analytical_macs(model: nn.Module, input_tensor: torch.Tensor):
    """
    Count Conv2d and Linear MACs with forward hooks.
    One MAC = one multiply-accumulate (one multiplication + one addition).
    """
    macs_by_layer = {"Conv2d": 0, "Linear": 0}
    handles = []

    def conv_hook(module, inputs, output):
        # output: [N, Cout, Hout, Wout]
        output_elements = output.numel()
        kernel_ops_per_output = (
            (module.in_channels // module.groups)
            * module.kernel_size[0]
            * module.kernel_size[1]
        )
        macs_by_layer["Conv2d"] += output_elements * kernel_ops_per_output

    def linear_hook(module, inputs, output):
        # Number of output elements multiplied by in_features.
        macs_by_layer["Linear"] += output.numel() * module.in_features

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))

    model.eval()
    with torch.no_grad():
        _ = model(input_tensor)

    for handle in handles:
        handle.remove()

    total_macs = macs_by_layer["Conv2d"] + macs_by_layer["Linear"]
    return total_macs, macs_by_layer


def main():
    output_dir = Path(__file__).resolve().parent
    csv_path = output_dir / "model_complexity_macs_flops_224.csv"
    json_path = output_dir / "model_complexity_macs_flops_224.json"

    torch.set_num_threads(1)
    models_to_profile = build_models()
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, device=DEVICE)

    rows = []
    for name, model in models_to_profile.items():
        model = model.to(DEVICE).eval()
        total_params, trainable_params = count_parameters(model)

        if name == "MaizeLeafNet" and total_params != 1_255_716:
            raise RuntimeError(
                "MaizeLeafNet reconstruction parameter count mismatch: "
                f"observed {total_params:,}; expected 1,255,716. "
                "Stop and reconcile the model definition before reporting."
            )

        total_macs, breakdown = analytical_macs(model, dummy)
        row = {
            "model": name,
            "input": f"1x3x{INPUT_SIZE}x{INPUT_SIZE}",
            "parameters_total": int(total_params),
            "parameters_trainable": int(trainable_params),
            "conv2d_macs": int(breakdown["Conv2d"]),
            "linear_macs": int(breakdown["Linear"]),
            "total_macs": int(total_macs),
            "total_gmacs_decimal": total_macs / 1e9,
            "flops_2_per_mac": int(2 * total_macs),
            "gflops_decimal_2_per_mac": (2 * total_macs) / 1e9,
            "counted_operations": "Conv2d and Linear only",
        }
        rows.append(row)

        print(
            f"{name:22s} | Params {total_params:>10,} | "
            f"MACs {total_macs / 1e9:>8.4f} G | "
            f"FLOPs {2 * total_macs / 1e9:>8.4f} G"
        )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": str(DEVICE),
        "input_shape": [1, 3, INPUT_SIZE, INPUT_SIZE],
        "class_count": NUM_CLASSES,
        "pretrained_weights_loaded": False,
        "checkpoints_loaded": False,
        "training_performed": False,
        "dataset_accessed": False,
        "mac_definition": (
            "One multiply-accumulate. FLOPs are reported as 2 x MACs."
        ),
        "counting_scope": (
            "Conv2d and Linear layers only; excludes BatchNorm, activations, "
            "pooling, preprocessing, memory movement, and other operations."
        ),
        "results": rows,
    }

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nRead-only analytical count completed.")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print("\nImportant: these are architecture-based operation estimates,")
    print("not measured latency, peak memory, or energy consumption.")


if __name__ == "__main__":
    main()
