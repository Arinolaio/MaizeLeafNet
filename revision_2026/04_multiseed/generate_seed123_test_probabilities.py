# =============================================================================
# MAIZELEAFNET v1.0
# R4 SEED 123 INDEPENDENT TEST PROBABILITY GENERATION
# =============================================================================
#
# Purpose:
#   Evaluate the frozen authoritative Seed-123 model on the unchanged
#   630-image independent test set and save the softmax probabilities
#   required for ROC curve generation.
#
# IMPORTANT:
#   - NO TRAINING
#   - NO OPTIMIZER
#   - NO SCHEDULER
#   - NO CHECKPOINT SELECTION
#   - NO TEST-SET TUNING
#   - NO TEST-SET MODIFICATION
#
# The Seed-123 checkpoint is a RAW PyTorch state_dict (OrderedDict).
#
# =============================================================================

import os
import csv
import numpy as np

import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

SEED = 123

BATCH_SIZE = 32
NUM_CLASSES = 4

CLASS_NAMES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot"
]

DEVICE = torch.device("cpu")


# =============================================================================
# 2. PATHS
# =============================================================================

PROJECT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        ".."
    )
)

TEST_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "test"
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR,
    "revision_2026",
    "04_multiseed",
    "results",
    "best_model_seed_123.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "independent_test",
    "seed_123_auc"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

PROBABILITIES_PATH = os.path.join(
    OUTPUT_DIR,
    "test_softmax_probabilities.csv"
)


# =============================================================================
# 3. HEADER
# =============================================================================

print("=" * 78)
print("MAIZELEAFNET v1.0")
print("R4 SEED 123 INDEPENDENT TEST PROBABILITY GENERATION")
print("=" * 78)

print(f"Seed                  : {SEED}")
print(f"Test directory        : {TEST_DIR}")
print(f"Checkpoint            : {CHECKPOINT_PATH}")
print(f"Probability output    : {PROBABILITIES_PATH}")


# =============================================================================
# 4. VERIFY PATHS
# =============================================================================

if not os.path.isdir(TEST_DIR):

    raise FileNotFoundError(
        "\nTEST DIRECTORY NOT FOUND.\n"
        f"{TEST_DIR}"
    )

if not os.path.isfile(CHECKPOINT_PATH):

    raise FileNotFoundError(
        "\nSEED 123 CHECKPOINT NOT FOUND.\n"
        f"{CHECKPOINT_PATH}"
    )


# =============================================================================
# 5. REPRODUCIBILITY
# =============================================================================

torch.manual_seed(SEED)
np.random.seed(SEED)


# =============================================================================
# 6. EXACT PLANTCNN ARCHITECTURE
# =============================================================================

class PlantCNN(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3, 32, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                32, 32, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),

            nn.Dropout2d(0.10),

            nn.MaxPool2d(2, 2),

            nn.Conv2d(
                32, 64, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                64, 64, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),

            nn.Dropout2d(0.10),

            nn.MaxPool2d(2, 2),

            nn.Conv2d(
                64, 128, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                128, 128, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),

            nn.Dropout2d(0.15),

            nn.MaxPool2d(2, 2),

            nn.Conv2d(
                128, 256, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                256, 256, 3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),

            nn.Dropout2d(0.20),

            nn.MaxPool2d(2, 2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.5),

            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(64, num_classes)
        )

        self._initialize_weights()


    def _initialize_weights(self):

        for m in self.modules():

            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_in"
                )

            elif isinstance(m, nn.BatchNorm2d):

                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Linear):

                nn.init.normal_(
                    m.weight,
                    0,
                    0.01
                )

                nn.init.zeros_(m.bias)


    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# =============================================================================
# 7. TEST TRANSFORM
# =============================================================================

test_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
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


# =============================================================================
# 8. LOAD TEST DATASET
# =============================================================================

test_data = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

print("\nTest dataset:")

print(
    f"  Images  : {len(test_data)}"
)

print(
    f"  Classes : {test_data.classes}"
)

print(
    f"  Mapping : {test_data.class_to_idx}"
)


# =============================================================================
# 9. VERIFY TEST DATASET
# =============================================================================

EXPECTED_TEST_IMAGES = 630

EXPECTED_MAPPING = {
    "Blight": 0,
    "Healthy": 1,
    "Rust": 2,
    "Spot": 3
}

if len(test_data) != EXPECTED_TEST_IMAGES:

    raise RuntimeError(
        "\nTEST DATASET SIZE ERROR.\n"
        f"Expected: {EXPECTED_TEST_IMAGES}\n"
        f"Found: {len(test_data)}"
    )

if test_data.class_to_idx != EXPECTED_MAPPING:

    raise RuntimeError(
        "\nCLASS MAPPING ERROR.\n"
        f"Expected: {EXPECTED_MAPPING}\n"
        f"Found: {test_data.class_to_idx}"
    )


# =============================================================================
# 10. TEST DATALOADER
# =============================================================================

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)


# =============================================================================
# 11. CREATE MODEL
# =============================================================================

model = PlantCNN(
    num_classes=NUM_CLASSES
)

model.to(DEVICE)


# =============================================================================
# 12. LOAD RAW STATE DICT
# =============================================================================

print("\nLoading frozen Seed-123 checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

print(
    f"Checkpoint object type: {type(checkpoint)}"
)


# =============================================================================
# 13. VERIFY CHECKPOINT STRUCTURE
# =============================================================================

if not isinstance(checkpoint, dict):

    raise RuntimeError(
        "\nUNEXPECTED CHECKPOINT FORMAT.\n"
        f"Expected dictionary/state_dict, found: "
        f"{type(checkpoint)}"
    )

print(
    f"Checkpoint parameters : {len(checkpoint)} tensors"
)


# =============================================================================
# 14. LOAD RAW STATE DICT
# =============================================================================
#
# IMPORTANT:
#
# Seed 123 uses:
#
#     OrderedDict(
#         "features.0.weight": ...,
#         ...
#         "classifier.7.bias": ...
#     )
#
# Therefore the entire checkpoint IS the state_dict.
#
# =============================================================================

try:

    model.load_state_dict(
        checkpoint,
        strict=True
    )

except RuntimeError as e:

    raise RuntimeError(
        "\nSEED-123 STATE DICT DOES NOT MATCH "
        "THE EXPECTED PLANTCNN ARCHITECTURE.\n\n"
        f"{e}"
    )


model.eval()

print(
    "Frozen Seed-123 state_dict loaded successfully."
)


# =============================================================================
# 15. VERIFY MODEL PARAMETER COUNT
# =============================================================================

total_params = sum(
    p.numel()
    for p in model.parameters()
)

print(
    f"Model parameters      : {total_params:,}"
)

if total_params != 1_255_716:

    raise RuntimeError(
        "\nMODEL PARAMETER COUNT MISMATCH.\n"
        f"Expected: 1,255,716\n"
        f"Found: {total_params:,}"
    )


# =============================================================================
# 16. INDEPENDENT TEST INFERENCE
# =============================================================================

print("\nRunning independent-test inference...")

all_targets = []
all_predictions = []
all_probabilities = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_targets.extend(
            labels.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


# =============================================================================
# 17. CONVERT ARRAYS
# =============================================================================

all_targets = np.asarray(
    all_targets
)

all_predictions = np.asarray(
    all_predictions
)

all_probabilities = np.asarray(
    all_probabilities
)


# =============================================================================
# 18. VERIFY OUTPUTS
# =============================================================================

if len(all_targets) != 630:

    raise RuntimeError(
        f"Expected 630 targets, found {len(all_targets)}."
    )

if len(all_predictions) != 630:

    raise RuntimeError(
        f"Expected 630 predictions, found {len(all_predictions)}."
    )

if all_probabilities.shape != (630, 4):

    raise RuntimeError(
        "Unexpected probability array shape: "
        f"{all_probabilities.shape}"
    )


# =============================================================================
# 19. VERIFY PROBABILITIES
# =============================================================================

probability_sums = np.sum(
    all_probabilities,
    axis=1
)

if not np.allclose(
    probability_sums,
    1.0,
    atol=1e-6
):

    raise RuntimeError(
        "\nSOFTMAX PROBABILITY VERIFICATION FAILED."
    )


# =============================================================================
# 20. SAVE SOFTMAX PROBABILITIES
# =============================================================================

print("\nSaving softmax probabilities...")

with open(
    PROBABILITIES_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Index",
        "True_Label",
        "True_Class",
        "Blight_Probability",
        "Healthy_Probability",
        "Rust_Probability",
        "Spot_Probability",
        "Predicted_Label",
        "Predicted_Class"
    ])

    for i in range(630):

        true_label = int(
            all_targets[i]
        )

        predicted_label = int(
            all_predictions[i]
        )

        writer.writerow([
            i,
            true_label,
            CLASS_NAMES[true_label],
            f"{all_probabilities[i, 0]:.10f}",
            f"{all_probabilities[i, 1]:.10f}",
            f"{all_probabilities[i, 2]:.10f}",
            f"{all_probabilities[i, 3]:.10f}",
            predicted_label,
            CLASS_NAMES[predicted_label]
        ])


# =============================================================================
# 21. FINAL OUTPUT
# =============================================================================

print("\n")
print("=" * 78)
print("SEED 123 PROBABILITY GENERATION COMPLETE")
print("=" * 78)

print(
    f"Independent test images : {len(all_targets)}"
)

print(
    f"Probability shape       : "
    f"{all_probabilities.shape}"
)

print(
    f"Model parameters        : "
    f"{total_params:,}"
)

print(
    f"Output                  : "
    f"{PROBABILITIES_PATH}"
)

print("\nIMPORTANT:")

print(
    "The authoritative frozen Seed-123 state_dict was used."
)

print(
    "No training, tuning, or checkpoint selection was performed."
)

print(
    "The unchanged 630-image independent test set was used "
    "only for evaluation."
)

print("=" * 78)