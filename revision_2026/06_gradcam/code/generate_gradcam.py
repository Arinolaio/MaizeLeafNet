"""
R6 — Grad-CAM Interpretability Analysis
MaizeLeafNet / PlantCNN

Purpose:
    Generate Grad-CAM visualizations for the frozen authoritative
    MaizeLeafNet checkpoint using representative images from the
    independent test set.

Protocol:
    - Frozen authoritative checkpoint
    - No training
    - No tuning
    - No checkpoint selection
    - Independent test set used only for post-training visualization
    - Seed 42
    - Four disease classes:
        Blight, Healthy, Rust, Spot
"""

import os
import sys
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms


# ============================================================
# PROJECT PATHS
# ============================================================

# This file is <repository>/revision_2026/06_gradcam/code/.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

REVISION_ROOT = PROJECT_ROOT / "revision_2026"

TEST_DIR = PROJECT_ROOT / "dataset" / "test"

CHECKPOINT_PATH = PROJECT_ROOT / "experiments" / "train4v2_rerun_2026_08" / "best_model.pth"

OUTPUT_DIR = REVISION_ROOT / "06_gradcam" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")


# ============================================================
# CLASS ORDER
# ============================================================

CLASS_NAMES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot",
]


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 72)
print("R6 — Grad-CAM Interpretability Analysis")
print("=" * 72)

print(f"Project root: {PROJECT_ROOT}")
print(f"Independent test directory: {TEST_DIR}")
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Device: {DEVICE}")
print(f"Seed: {SEED}")
print()

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Independent test directory not found:\n{TEST_DIR}"
    )

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Authoritative checkpoint not found:\n{CHECKPOINT_PATH}\n\n"
        "Verify the checkpoint path before running R6."
    )


# ============================================================
# IMPORT AUTHORITATIVE MODEL
# ============================================================

sys.path.insert(0, str(PROJECT_ROOT))

from models.plant_cnnv2 import PlantCNN


print("=" * 72)
print("Creating authoritative MaizeLeafNet architecture...")
print("=" * 72)

model = PlantCNN(num_classes=len(CLASS_NAMES))

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
)

# Support both complete checkpoint dictionaries and raw state_dict files.
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(checkpoint["model_state_dict"])
    checkpoint_epoch = checkpoint.get("epoch", "unknown")
    checkpoint_seed = checkpoint.get("seed", "unknown")
else:
    model.load_state_dict(checkpoint)
    checkpoint_epoch = "unknown"
    checkpoint_seed = "unknown"

model.to(DEVICE)
model.eval()

for parameter in model.parameters():
    parameter.requires_grad = True

print("Frozen checkpoint loaded successfully.")
print(f"Checkpoint epoch: {checkpoint_epoch}")
print(f"Checkpoint seed:  {checkpoint_seed}")
print()


# ============================================================
# LOCATE LAST CONVOLUTIONAL LAYER
# ============================================================

print("=" * 72)
print("Locating final convolutional layer...")
print("=" * 72)

last_conv_layer = None
last_conv_name = None

for name, module in model.named_modules():
    if isinstance(module, torch.nn.Conv2d):
        last_conv_layer = module
        last_conv_name = name

if last_conv_layer is None:
    raise RuntimeError(
        "No Conv2d layer was found in the model."
    )

print(f"Grad-CAM target layer: {last_conv_name}")
print()


# ============================================================
# GRAD-CAM HOOKS
# ============================================================

activations = None
gradients = None


def forward_hook(module, input_tensor, output):
    global activations
    activations = output


def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]


forward_handle = last_conv_layer.register_forward_hook(
    forward_hook
)

backward_handle = last_conv_layer.register_full_backward_hook(
    backward_hook
)


# ============================================================
# FIND ONE REPRESENTATIVE IMAGE PER CLASS
# ============================================================

print("=" * 72)
print("Selecting representative independent-test images...")
print("=" * 72)

selected_images = {}

for class_name in CLASS_NAMES:

    class_dir = TEST_DIR / class_name

    if not class_dir.exists():
        raise FileNotFoundError(
            f"Class directory not found:\n{class_dir}"
        )

    image_files = sorted([
        p for p in class_dir.iterdir()
        if p.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp",
        }
    ])

    if not image_files:
        raise RuntimeError(
            f"No images found in:\n{class_dir}"
        )

    # Deterministic selection.
    selected_images[class_name] = image_files[0]

    print(
        f"{class_name}: "
        f"{selected_images[class_name].name}"
    )

print()


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================

def generate_gradcam(image_path):

    global activations
    global gradients

    activations = None
    gradients = None

    original_image = Image.open(image_path).convert("RGB")

    input_tensor = transform(original_image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    model.zero_grad(set_to_none=True)

    output = model(input_tensor)

    probabilities = F.softmax(output, dim=1)

    predicted_index = int(
        torch.argmax(probabilities, dim=1).item()
    )

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        probabilities[0, predicted_index].item()
    )

    # --------------------------------------------------------
    # Backward pass for predicted class
    # --------------------------------------------------------

    target_score = output[0, predicted_index]

    target_score.backward()

    if activations is None:
        raise RuntimeError(
            "Grad-CAM activations were not captured."
        )

    if gradients is None:
        raise RuntimeError(
            "Grad-CAM gradients were not captured."
        )

    # --------------------------------------------------------
    # Grad-CAM calculation
    # --------------------------------------------------------

    weights = gradients.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = (weights * activations).sum(
        dim=1,
        keepdim=True
    )

    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )

    cam = cam.squeeze().detach().cpu().numpy()

    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max > cam_min:
        cam = (cam - cam_min) / (
            cam_max - cam_min
        )
    else:
        cam = np.zeros_like(cam)

    return (
        original_image,
        cam,
        predicted_class,
        confidence,
        probabilities.detach().cpu().numpy()[0],
    )


# ============================================================
# SAVE VISUALIZATION
# ============================================================

def save_gradcam_visualization(
    original_image,
    cam,
    true_class,
    predicted_class,
    confidence,
    output_path,
):

    resized_original = original_image.resize(
        (224, 224)
    )

    original_array = np.asarray(
        resized_original
    ).astype(np.float32) / 255.0

    # Use matplotlib's standard colormap for visualization.
    heatmap = plt.get_cmap("jet")(cam)[..., :3]

    alpha = 0.45

    overlay = (
        (1 - alpha) * original_array
        + alpha * heatmap
    )

    overlay = np.clip(
        overlay,
        0.0,
        1.0,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    axes[0].imshow(original_array)
    axes[0].set_title(
        f"Original\nTrue: {true_class}"
    )
    axes[0].axis("off")

    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title(
        "Grad-CAM"
    )
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(
        f"Overlay\nPred: {predicted_class} "
        f"({confidence:.3f})"
    )
    axes[2].axis("off")

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# RUN GRAD-CAM
# ============================================================

print("=" * 72)
print("Generating Grad-CAM visualizations...")
print("=" * 72)

results = []

for true_class in CLASS_NAMES:

    image_path = selected_images[true_class]

    print()
    print(f"True class: {true_class}")
    print(f"Image:      {image_path.name}")

    (
        original_image,
        cam,
        predicted_class,
        confidence,
        probabilities,
    ) = generate_gradcam(image_path)

    output_path = (
        OUTPUT_DIR
        / f"gradcam_{true_class.lower()}.png"
    )

    save_gradcam_visualization(
        original_image=original_image,
        cam=cam,
        true_class=true_class,
        predicted_class=predicted_class,
        confidence=confidence,
        output_path=output_path,
    )

    results.append({
        "true_class": true_class,
        "image": str(image_path),
        "predicted_class": predicted_class,
        "confidence": confidence,
        "output": str(output_path),
    })

    print(
        f"Prediction: {predicted_class}"
    )

    print(
        f"Confidence: {confidence:.6f}"
    )

    print(
        f"Saved:      {output_path}"
    )


# ============================================================
# SAVE TEXT SUMMARY
# ============================================================

summary_path = OUTPUT_DIR / "gradcam_summary.txt"

with open(
    summary_path,
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "R6 — Grad-CAM Interpretability Analysis\n"
    )
    f.write("=" * 60 + "\n\n")

    f.write(
        f"Model: MaizeLeafNet / PlantCNN\n"
    )
    f.write(
        f"Seed: {SEED}\n"
    )
    f.write(
        f"Checkpoint epoch: {checkpoint_epoch}\n"
    )
    f.write(
        f"Checkpoint seed: {checkpoint_seed}\n"
    )
    f.write(
        f"Device: {DEVICE}\n"
    )
    f.write(
        f"Grad-CAM target layer: {last_conv_name}\n"
    )

    f.write(
        "\nProtocol:\n"
    )
    f.write(
        "Independent test set used only for "
        "post-training visualization.\n"
    )
    f.write(
        "No training, tuning, or checkpoint selection "
        "was performed.\n"
    )

    f.write("\nResults:\n")

    for result in results:

        f.write(
            f"\nTrue class: {result['true_class']}\n"
        )
        f.write(
            f"Image: {result['image']}\n"
        )
        f.write(
            f"Prediction: {result['predicted_class']}\n"
        )
        f.write(
            f"Confidence: {result['confidence']:.6f}\n"
        )
        f.write(
            f"Visualization: {result['output']}\n"
        )


# ============================================================
# CLEAN UP HOOKS
# ============================================================

forward_handle.remove()
backward_handle.remove()


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 72)
print("R6 GRAD-CAM COMPLETE")
print("=" * 72)

print(f"Output directory:")
print(OUTPUT_DIR)

print()
print("Generated visualizations:")

for result in results:
    print(
        f"  {result['output']}"
    )

print()
print(f"Summary: {summary_path}")

print()
print(
    "Independent test set was used only for "
    "post-training visualization."
)

print(
    "No training, tuning, or checkpoint selection "
    "was performed."
)

print("=" * 72)
