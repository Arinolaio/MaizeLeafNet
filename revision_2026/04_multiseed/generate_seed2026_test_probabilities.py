# =============================================================================
# MAIZELEAFNET v1.0
# R4 SEED 2026 INDEPENDENT TEST PROBABILITY GENERATION
# =============================================================================
#
# Purpose:
#   Evaluate the frozen authoritative Seed-2026 checkpoint on the unchanged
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
# The Seed-2026 checkpoint is expected to be a RAW PyTorch state_dict
# (OrderedDict), as with the Seed-123 checkpoint.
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

SEED = 2026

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
# 2. PROJECT PATH
# =============================================================================

PROJECT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        ".."
    )
)


# =============================================================================
# 3. DATASET / CHECKPOINT / OUTPUT PATHS
# =============================================================================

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
    "best_model_seed_2026.pth"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "independent_test",
    "seed_2026_auc"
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
# 4. HEADER
# =============================================================================

print("=" * 78)
print("MAIZELEAFNET v1.0")
print("R4 SEED 2026 INDEPENDENT TEST PROBABILITY GENERATION")
print("=" * 78)

print(
    f"Seed                  : {SEED}"
)

print(
    f"Test directory        : {TEST_DIR}"
)

print(
    f"Checkpoint             : {CHECKPOINT_PATH}"
)

print(
    f"Probability output     : {PROBABILITIES_PATH}"
)


# =============================================================================
# 5. VERIFY PATHS
# =============================================================================

if not os.path.isdir(TEST_DIR):

    raise FileNotFoundError(
        "\nTEST DIRECTORY NOT FOUND.\n"
        f"{TEST_DIR}"
    )


if not os.path.isfile(CHECKPOINT_PATH):

    raise FileNotFoundError(
        "\nSEED-2026 CHECKPOINT NOT FOUND.\n"
        f"{CHECKPOINT_PATH}"
    )


# =============================================================================
# 6. REPRODUCIBILITY
# =============================================================================

torch.manual_seed(SEED)

np.random.seed(SEED)


# =============================================================================
# 7. EXACT MAIZELEAFNET / PlantCNN ARCHITECTURE
# =============================================================================

class PlantCNN(nn.Module):

    def __init__(
        self,
        num_classes=4
    ):

        super().__init__()

        self.features = nn.Sequential(

            # -------------------------------------------------------------
            # Block 1
            # -------------------------------------------------------------

            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.SiLU(
                inplace=True
            ),

            nn.Conv2d(
                in_channels=32,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.SiLU(
                inplace=True
            ),

            nn.Dropout2d(
                0.10
            ),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # -------------------------------------------------------------
            # Block 2
            # -------------------------------------------------------------

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.SiLU(
                inplace=True
            ),

            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.SiLU(
                inplace=True
            ),

            nn.Dropout2d(
                0.10
            ),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # -------------------------------------------------------------
            # Block 3
            # -------------------------------------------------------------

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(128),

            nn.SiLU(
                inplace=True
            ),

            nn.Conv2d(
                in_channels=128,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(128),

            nn.SiLU(
                inplace=True
            ),

            nn.Dropout2d(
                0.15
            ),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            # -------------------------------------------------------------
            # Block 4
            # -------------------------------------------------------------

            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(256),

            nn.SiLU(
                inplace=True
            ),

            nn.Conv2d(
                in_channels=256,
                out_channels=256,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(256),

            nn.SiLU(
                inplace=True
            ),

            nn.Dropout2d(
                0.20
            ),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                256,
                256
            ),

            nn.SiLU(
                inplace=True
            ),

            nn.Dropout(
                0.5
            ),

            nn.Linear(
                256,
                64
            ),

            nn.SiLU(
                inplace=True
            ),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                64,
                num_classes
            )
        )


        self._initialize_weights()


    # =========================================================================
    # WEIGHT INITIALIZATION
    # =========================================================================

    def _initialize_weights(
        self
    ):

        for module in self.modules():

            if isinstance(
                module,
                nn.Conv2d
            ):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_in"
                )


            elif isinstance(
                module,
                nn.BatchNorm2d
            ):

                nn.init.ones_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )


            elif isinstance(
                module,
                nn.Linear
            ):

                nn.init.normal_(
                    module.weight,
                    0,
                    0.01
                )

                nn.init.zeros_(
                    module.bias
                )


    # =========================================================================
    # FORWARD
    # =========================================================================

    def forward(
        self,
        x
    ):

        x = self.features(
            x
        )

        x = self.classifier(
            x
        )

        return x


# =============================================================================
# 8. TEST TRANSFORM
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
# 9. LOAD INDEPENDENT TEST DATASET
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
# 10. VERIFY TEST DATASET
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
        f"Found: {len(test_data)}\n\n"
        "DO NOT CONTINUE."
    )


if test_data.class_to_idx != EXPECTED_MAPPING:

    raise RuntimeError(
        "\nCLASS MAPPING ERROR.\n\n"
        f"Expected:\n{EXPECTED_MAPPING}\n\n"
        f"Found:\n{test_data.class_to_idx}\n\n"
        "DO NOT CONTINUE."
    )


# =============================================================================
# 11. TEST DATALOADER
# =============================================================================

test_loader = DataLoader(

    test_data,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0,

    pin_memory=False
)


# =============================================================================
# 12. CREATE MODEL
# =============================================================================

model = PlantCNN(
    num_classes=NUM_CLASSES
)

model.to(
    DEVICE
)


# =============================================================================
# 13. LOAD FROZEN CHECKPOINT
# =============================================================================

print(
    "\nLoading frozen Seed-2026 checkpoint..."
)


checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)


print(
    f"Checkpoint object type: {type(checkpoint)}"
)


# =============================================================================
# 14. VERIFY CHECKPOINT FORMAT
# =============================================================================
#
# The Seed-123 checkpoint was confirmed to be:
#
#     collections.OrderedDict
#
# containing the model state_dict directly.
#
# We expect Seed-2026 to use the same format.
#
# =============================================================================

if not isinstance(
    checkpoint,
    dict
):

    raise RuntimeError(
        "\nUNEXPECTED CHECKPOINT FORMAT.\n"
        f"Expected a dictionary/state_dict.\n"
        f"Found: {type(checkpoint)}"
    )


print(
    f"Checkpoint tensors    : {len(checkpoint)}"
)


# =============================================================================
# 15. VERIFY STATE-DICT KEYS
# =============================================================================

model_state_keys = set(
    model.state_dict().keys()
)

checkpoint_keys = set(
    checkpoint.keys()
)


missing_keys = (
    model_state_keys -
    checkpoint_keys
)

unexpected_keys = (
    checkpoint_keys -
    model_state_keys
)


if missing_keys:

    raise RuntimeError(
        "\nSEED-2026 CHECKPOINT IS MISSING MODEL PARAMETERS.\n\n"
        f"Missing keys:\n{sorted(missing_keys)}"
    )


if unexpected_keys:

    raise RuntimeError(
        "\nSEED-2026 CHECKPOINT CONTAINS UNEXPECTED PARAMETERS.\n\n"
        f"Unexpected keys:\n{sorted(unexpected_keys)}"
    )


# =============================================================================
# 16. LOAD RAW STATE DICT
# =============================================================================

try:

    model.load_state_dict(
        checkpoint,
        strict=True
    )

except RuntimeError as error:

    raise RuntimeError(
        "\nSEED-2026 STATE DICT DOES NOT MATCH "
        "THE EXPECTED PlantCNN ARCHITECTURE.\n\n"
        f"{error}"
    )


model.eval()


print(
    "Frozen Seed-2026 state_dict loaded successfully."
)


# =============================================================================
# 17. VERIFY MODEL PARAMETER COUNT
# =============================================================================

total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)


trainable_params = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)


print(
    f"Model parameters      : {total_params:,}"
)

print(
    f"Trainable parameters  : {trainable_params:,}"
)


if total_params != 1_255_716:

    raise RuntimeError(
        "\nMODEL PARAMETER COUNT MISMATCH.\n"
        f"Expected: 1,255,716\n"
        f"Found: {total_params:,}"
    )


# =============================================================================
# 18. INDEPENDENT TEST INFERENCE
# =============================================================================

print(
    "\nRunning independent-test inference..."
)


all_targets = []

all_predictions = []

all_probabilities = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(
            DEVICE
        )

        outputs = model(
            images
        )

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
# 19. CONVERT TO NUMPY ARRAYS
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
# 20. VERIFY OUTPUT COUNTS
# =============================================================================

if len(all_targets) != EXPECTED_TEST_IMAGES:

    raise RuntimeError(
        "\nTARGET COUNT ERROR.\n"
        f"Expected: {EXPECTED_TEST_IMAGES}\n"
        f"Found: {len(all_targets)}"
    )


if len(all_predictions) != EXPECTED_TEST_IMAGES:

    raise RuntimeError(
        "\nPREDICTION COUNT ERROR.\n"
        f"Expected: {EXPECTED_TEST_IMAGES}\n"
        f"Found: {len(all_predictions)}"
    )


if all_probabilities.shape != (
    EXPECTED_TEST_IMAGES,
    NUM_CLASSES
):

    raise RuntimeError(
        "\nPROBABILITY ARRAY SHAPE ERROR.\n"
        f"Expected: "
        f"({EXPECTED_TEST_IMAGES}, {NUM_CLASSES})\n"
        f"Found: {all_probabilities.shape}"
    )


# =============================================================================
# 21. VERIFY SOFTMAX PROBABILITIES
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
        "\nSOFTMAX PROBABILITY VERIFICATION FAILED.\n"
        "Probability rows do not sum to 1."
    )


if np.any(
    all_probabilities < 0
):

    raise RuntimeError(
        "\nINVALID PROBABILITIES DETECTED.\n"
        "Negative probability value found."
    )


# =============================================================================
# 22. VERIFY PREDICTIONS AGAINST PROBABILITY ARGMAX
# =============================================================================

probability_predictions = np.argmax(
    all_probabilities,
    axis=1
)


if not np.array_equal(
    all_predictions,
    probability_predictions
):

    raise RuntimeError(
        "\nPREDICTION CONSISTENCY ERROR.\n"
        "Argmax of softmax probabilities does not match "
        "model predictions."
    )


# =============================================================================
# 23. CALCULATE TEST ACCURACY
# =============================================================================

test_accuracy = np.mean(
    all_targets ==
    all_predictions
)


test_accuracy_percent = (
    test_accuracy * 100
)


# =============================================================================
# 24. SAVE SOFTMAX PROBABILITIES
# =============================================================================

print(
    "\nSaving softmax probabilities..."
)


with open(
    PROBABILITIES_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(
        file
    )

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


    for index in range(
        EXPECTED_TEST_IMAGES
    ):

        true_label = int(
            all_targets[index]
        )

        predicted_label = int(
            all_predictions[index]
        )


        writer.writerow([

            index,

            true_label,

            CLASS_NAMES[true_label],

            f"{all_probabilities[index, 0]:.10f}",

            f"{all_probabilities[index, 1]:.10f}",

            f"{all_probabilities[index, 2]:.10f}",

            f"{all_probabilities[index, 3]:.10f}",

            predicted_label,

            CLASS_NAMES[predicted_label]

        ])


# =============================================================================
# 25. FINAL VERIFICATION
# =============================================================================

print("\n")
print("=" * 78)
print("SEED 2026 PROBABILITY GENERATION COMPLETE")
print("=" * 78)

print(
    f"Independent test images : "
    f"{len(all_targets)}"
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
    f"Independent test acc.   : "
    f"{test_accuracy_percent:.4f}%"
)

print(
    f"Probability output      : "
    f"{PROBABILITIES_PATH}"
)

print("\nIMPORTANT:")

print(
    "The frozen Seed-2026 checkpoint was used."
)

print(
    "No training, checkpoint selection, or tuning was performed."
)

print(
    "The unchanged 630-image independent test set was used "
    "only for evaluation."
)

print(
    "Softmax probabilities were saved for subsequent "
    "one-vs-rest ROC/AUC analysis."
)

print("=" * 78)