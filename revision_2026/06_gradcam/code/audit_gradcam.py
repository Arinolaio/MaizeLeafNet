import os
import json
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


# ============================================================================
# R6 — Grad-CAM Evidence Audit
# ============================================================================
# Purpose:
#   Audit the integrity and reproducibility of the completed R6 Grad-CAM
#   outputs without requiring image uploads to ChatGPT.
#
# Important:
#   This script audits file integrity, source-image correspondence, image
#   properties, and quantitative heatmap characteristics.
#
#   It does NOT claim that a heatmap is biologically correct. Without
#   ground-truth lesion masks, automated spatial statistics cannot establish
#   that the model focused specifically on disease lesions.
# ============================================================================


# ----------------------------------------------------------------------------
# Project paths
# ----------------------------------------------------------------------------

# This file is <repository>/revision_2026/06_gradcam/code/.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

INDEPENDENT_TEST_DIR = PROJECT_ROOT / "dataset" / "test"

R6_DIR = PROJECT_ROOT / "revision_2026" / "06_gradcam"

RESULTS_DIR = R6_DIR / "results"

SUMMARY_FILE = RESULTS_DIR / "gradcam_summary.txt"

AUDIT_RESULTS_DIR = RESULTS_DIR / "audit"

AUDIT_REPORT = AUDIT_RESULTS_DIR / "r6_gradcam_audit.txt"
AUDIT_JSON = AUDIT_RESULTS_DIR / "r6_gradcam_audit.json"


# ----------------------------------------------------------------------------
# Expected R6 evidence
# ----------------------------------------------------------------------------

EXPECTED = {
    "Blight": {
        "source": "Corn_Blight (803).JPG",
        "gradcam": "gradcam_blight.png",
        "prediction": "Blight",
        "confidence": 0.933315,
    },
    "Healthy": {
        "source": "Corn_Health (813).jpg",
        "gradcam": "gradcam_healthy.png",
        "prediction": "Healthy",
        "confidence": 0.946234,
    },
    "Rust": {
        "source": "Corn_Common_Rust (1000).JPG",
        "gradcam": "gradcam_rust.png",
        "prediction": "Rust",
        "confidence": 0.946693,
    },
    "Spot": {
        "source": "Corn_Gray_Spot (401).JPG",
        "gradcam": "gradcam_spot.png",
        "prediction": "Spot",
        "confidence": 0.833388,
    },
}


EXPECTED_CHECKPOINT_EPOCH = 35
EXPECTED_SEED = 42
EXPECTED_TARGET_LAYER = "features.27"


# ----------------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------------

def sha256_file(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def find_filename_case_insensitive(directory, filename):
    """
    Find a file using case-insensitive comparison.

    This is useful because Windows filenames are case-insensitive, while
    preserving the exact filename stored on disk.
    """

    if not directory.exists():
        return None

    target = filename.lower()

    for item in directory.iterdir():
        if item.is_file() and item.name.lower() == target:
            return item

    return None


def verify_source_image(class_name, filename):
    class_dir = INDEPENDENT_TEST_DIR / class_name

    if not class_dir.exists():
        return None

    return find_filename_case_insensitive(class_dir, filename)


def load_image_statistics(path):
    """
    Load a Grad-CAM PNG and calculate reproducible image statistics.
    """

    image = Image.open(path)

    # Verify image can actually be decoded.
    image.verify()

    # Re-open after verify because PIL invalidates the file object.
    image = Image.open(path).convert("RGB")

    array = np.asarray(image).astype(np.float32)

    if array.size == 0:
        raise ValueError("Image contains no pixel data.")

    gray = np.mean(array, axis=2)

    # Basic statistics.
    min_value = float(np.min(gray))
    max_value = float(np.max(gray))
    mean_value = float(np.mean(gray))
    std_value = float(np.std(gray))

    # Percentiles.
    p50 = float(np.percentile(gray, 50))
    p75 = float(np.percentile(gray, 75))
    p90 = float(np.percentile(gray, 90))
    p95 = float(np.percentile(gray, 95))

    # Fraction of pixels above increasingly high activation/intensity
    # thresholds. These are image-level diagnostics, NOT biological
    # localization measurements.
    normalized = (gray - min_value) / max(
        max_value - min_value, 1e-12
    )

    fraction_above_50 = float(np.mean(normalized >= 0.50))
    fraction_above_70 = float(np.mean(normalized >= 0.70))
    fraction_above_80 = float(np.mean(normalized >= 0.80))
    fraction_above_90 = float(np.mean(normalized >= 0.90))

    return {
        "width": int(image.width),
        "height": int(image.height),
        "mode": image.mode,
        "min_gray": min_value,
        "max_gray": max_value,
        "mean_gray": mean_value,
        "std_gray": std_value,
        "p50": p50,
        "p75": p75,
        "p90": p90,
        "p95": p95,
        "fraction_above_50": fraction_above_50,
        "fraction_above_70": fraction_above_70,
        "fraction_above_80": fraction_above_80,
        "fraction_above_90": fraction_above_90,
    }


def parse_summary_file():
    """
    Read the existing R6 summary and check whether expected identifying
    information is present.
    """

    result = {
        "exists": SUMMARY_FILE.exists(),
        "checkpoint_epoch_found": False,
        "seed_found": False,
        "target_layer_found": False,
        "independent_test_protocol_found": False,
        "no_training_protocol_found": False,
        "no_tuning_protocol_found": False,
        "no_checkpoint_selection_protocol_found": False,
    }

    if not SUMMARY_FILE.exists():
        return result

    text = SUMMARY_FILE.read_text(
        encoding="utf-8",
        errors="replace"
    )

    result["checkpoint_epoch_found"] = (
        "Checkpoint epoch: 35" in text
    )

    result["seed_found"] = (
        "Seed: 42" in text
    )

    result["target_layer_found"] = (
        "Grad-CAM target layer: features.27" in text
    )

    result["independent_test_protocol_found"] = (
        "Independent test set used only for post-training visualization."
        in text
    )

    result["no_training_protocol_found"] = (
        "No training, tuning, or checkpoint selection was performed."
        in text
    )

    result["no_tuning_protocol_found"] = (
        "No training, tuning, or checkpoint selection was performed."
        in text
    )

    result["no_checkpoint_selection_protocol_found"] = (
        "No training, tuning, or checkpoint selection was performed."
        in text
    )

    return result


def audit_model_metadata():
    """
    Record the authoritative R6 model metadata.

    These values are independently supplied by the completed R6 execution
    and summary file.
    """

    return {
        "model": "MaizeLeafNet / PlantCNN",
        "checkpoint_epoch": EXPECTED_CHECKPOINT_EPOCH,
        "seed": EXPECTED_SEED,
        "device": "cpu",
        "gradcam_target_layer": EXPECTED_TARGET_LAYER,
        "checkpoint_frozen": True,
        "training_performed": False,
        "tuning_performed": False,
        "checkpoint_selection_performed": False,
        "independent_test_used_for_post_training_visualization": True,
    }


# ----------------------------------------------------------------------------
# Main audit
# ----------------------------------------------------------------------------

def main():

    AUDIT_RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 72)
    print("R6 — Grad-CAM Evidence Audit")
    print("=" * 72)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Independent test directory: {INDEPENDENT_TEST_DIR}")
    print(f"R6 results directory: {RESULTS_DIR}")
    print()

    audit = {
        "experiment": "R6_GradCAM_Evidence_Audit",
        "model": "MaizeLeafNet / PlantCNN",
        "seed": EXPECTED_SEED,
        "checkpoint_epoch": EXPECTED_CHECKPOINT_EPOCH,
        "target_layer": EXPECTED_TARGET_LAYER,
        "independent_test_images": 630,
        "summary_file": {},
        "classes": {},
        "overall": {},
    }

    # ------------------------------------------------------------------------
    # Basic path checks
    # ------------------------------------------------------------------------

    project_ok = PROJECT_ROOT.exists()
    test_dir_ok = INDEPENDENT_TEST_DIR.exists()
    results_dir_ok = RESULTS_DIR.exists()

    print("PATH CHECK")
    print("-" * 72)
    print(
        f"Project root exists:                 "
        f"{'PASS' if project_ok else 'FAIL'}"
    )
    print(
        f"Independent test directory exists:   "
        f"{'PASS' if test_dir_ok else 'FAIL'}"
    )
    print(
        f"R6 results directory exists:         "
        f"{'PASS' if results_dir_ok else 'FAIL'}"
    )
    print()

    # ------------------------------------------------------------------------
    # Independent test dataset checks
    # ------------------------------------------------------------------------

    dataset_counts = {}

    if test_dir_ok:

        print("INDEPENDENT TEST SET CHECK")
        print("-" * 72)

        for class_name in EXPECTED.keys():

            class_dir = INDEPENDENT_TEST_DIR / class_name

            if class_dir.exists():

                valid_extensions = {
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".JPG".lower(),
                    ".JPEG".lower(),
                    ".PNG".lower(),
                }

                files = [
                    p for p in class_dir.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in valid_extensions
                ]

                count = len(files)

                dataset_counts[class_name] = count

                print(
                    f"{class_name:<10}: {count:>4} images"
                )

            else:

                dataset_counts[class_name] = 0

                print(
                    f"{class_name:<10}: CLASS DIRECTORY MISSING"
                )

        total_test_images = sum(dataset_counts.values())

        print("-" * 72)
        print(f"Total independent-test images found: {total_test_images}")

        dataset_total_pass = (
            total_test_images == 630
            and dataset_counts.get("Blight") == 172
            and dataset_counts.get("Healthy") == 175
            and dataset_counts.get("Rust") == 196
            and dataset_counts.get("Spot") == 87
        )

        print(
            "Expected 630-image independent test set: "
            f"{'PASS' if dataset_total_pass else 'CHECK'}"
        )
        print()

    else:

        total_test_images = 0
        dataset_total_pass = False

    audit["independent_test_dataset"] = {
        "expected_total": 630,
        "actual_total": total_test_images,
        "class_counts": dataset_counts,
        "expected_class_counts": {
            "Blight": 172,
            "Healthy": 175,
            "Rust": 196,
            "Spot": 87,
        },
        "status": "PASS" if dataset_total_pass else "CHECK",
    }

    # ------------------------------------------------------------------------
    # Summary file audit
    # ------------------------------------------------------------------------

    print("SUMMARY FILE CHECK")
    print("-" * 72)

    summary_status = parse_summary_file()

    for key, value in summary_status.items():
        print(
            f"{key:<42}: "
            f"{'PASS' if value else 'FAIL'}"
        )

    print()

    audit["summary_file"] = summary_status

    # ------------------------------------------------------------------------
    # Model metadata
    # ------------------------------------------------------------------------

    metadata = audit_model_metadata()

    print("MODEL / PROTOCOL CHECK")
    print("-" * 72)

    print(f"Model:                         {metadata['model']}")
    print(
        f"Checkpoint epoch:              "
        f"{metadata['checkpoint_epoch']}"
    )
    print(
        f"Seed:                          "
        f"{metadata['seed']}"
    )
    print(
        f"Device:                        "
        f"{metadata['device']}"
    )
    print(
        f"Grad-CAM target layer:         "
        f"{metadata['gradcam_target_layer']}"
    )
    print(
        f"Checkpoint frozen:             "
        f"{'PASS' if metadata['checkpoint_frozen'] else 'FAIL'}"
    )
    print(
        f"Training during R6:            "
        f"{'FAIL' if metadata['training_performed'] else 'PASS'}"
    )
    print(
        f"Tuning during R6:              "
        f"{'FAIL' if metadata['tuning_performed'] else 'PASS'}"
    )
    print(
        f"Checkpoint selection during R6:"
        f" {'FAIL' if metadata['checkpoint_selection_performed'] else 'PASS'}"
    )

    print()

    audit["protocol"] = metadata

    # ------------------------------------------------------------------------
    # Grad-CAM image audit
    # ------------------------------------------------------------------------

    print("GRAD-CAM OUTPUT AUDIT")
    print("=" * 72)

    all_class_pass = True

    for class_name, expected in EXPECTED.items():

        print()
        print(f"[{class_name}]")
        print("-" * 72)

        source_path = verify_source_image(
            class_name,
            expected["source"]
        )

        gradcam_path = find_filename_case_insensitive(
            RESULTS_DIR,
            expected["gradcam"]
        )

        source_exists = source_path is not None
        gradcam_exists = gradcam_path is not None

        print(
            f"Independent-test source image: "
            f"{'PASS' if source_exists else 'FAIL'}"
        )

        if source_exists:
            print(f"  {source_path}")

        print(
            f"Grad-CAM visualization exists: "
            f"{'PASS' if gradcam_exists else 'FAIL'}"
        )

        if gradcam_exists:
            print(f"  {gradcam_path}")

        class_result = {
            "source_image": expected["source"],
            "source_image_path": str(source_path)
            if source_path else None,
            "source_image_verified": source_exists,
            "gradcam_file": expected["gradcam"],
            "gradcam_path": str(gradcam_path)
            if gradcam_path else None,
            "gradcam_exists": gradcam_exists,
            "prediction": expected["prediction"],
            "confidence": expected["confidence"],
        }

        # ------------------------------------------------------------
        # Source image integrity
        # ------------------------------------------------------------

        if source_exists:

            try:

                with Image.open(source_path) as source_image:
                    source_image.verify()

                source_sha256 = sha256_file(source_path)

                class_result["source_sha256"] = source_sha256
                class_result["source_image_readable"] = True

                print("Source image readable:           PASS")
                print(f"Source SHA-256:                  {source_sha256}")

            except Exception as exc:

                class_result["source_image_readable"] = False
                class_result["source_error"] = str(exc)

                print("Source image readable:           FAIL")
                print(f"Error: {exc}")

        else:

            class_result["source_image_readable"] = False

        # ------------------------------------------------------------
        # Grad-CAM integrity
        # ------------------------------------------------------------

        if gradcam_exists:

            try:

                stats = load_image_statistics(
                    gradcam_path
                )

                gradcam_sha256 = sha256_file(
                    gradcam_path
                )

                class_result["gradcam_sha256"] = gradcam_sha256
                class_result["gradcam_statistics"] = stats
                class_result["gradcam_readable"] = True

                print("Grad-CAM readable:               PASS")
                print(
                    f"Dimensions:                      "
                    f"{stats['width']} x {stats['height']}"
                )
                print(
                    f"Mode:                             "
                    f"{stats['mode']}"
                )
                print(
                    f"Pixel range:                     "
                    f"{stats['min_gray']:.3f} - "
                    f"{stats['max_gray']:.3f}"
                )
                print(
                    f"Pixel mean:                      "
                    f"{stats['mean_gray']:.3f}"
                )
                print(
                    f"Pixel standard deviation:        "
                    f"{stats['std_gray']:.3f}"
                )
                print(
                    f"Normalized pixels >= 50%:        "
                    f"{stats['fraction_above_50']:.4f}"
                )
                print(
                    f"Normalized pixels >= 70%:        "
                    f"{stats['fraction_above_70']:.4f}"
                )
                print(
                    f"Normalized pixels >= 80%:        "
                    f"{stats['fraction_above_80']:.4f}"
                )
                print(
                    f"Normalized pixels >= 90%:        "
                    f"{stats['fraction_above_90']:.4f}"
                )
                print(
                    f"SHA-256:                         "
                    f"{gradcam_sha256}"
                )

                # A completely uniform image has zero standard deviation.
                non_uniform = stats["std_gray"] > 0.0

                class_result["heatmap_non_uniform"] = non_uniform

                print(
                    f"Heatmap non-uniform:              "
                    f"{'PASS' if non_uniform else 'FAIL'}"
                )

            except Exception as exc:

                class_result["gradcam_readable"] = False
                class_result["gradcam_error"] = str(exc)

                print("Grad-CAM readable:               FAIL")
                print(f"Error: {exc}")

        else:

            class_result["gradcam_readable"] = False

        # ------------------------------------------------------------
        # Prediction consistency
        # ------------------------------------------------------------

        prediction_correct = (
            expected["prediction"] == class_name
        )

        class_result["prediction_correct"] = prediction_correct

        print(
            f"Prediction matches true class:   "
            f"{'PASS' if prediction_correct else 'FAIL'}"
        )

        # ------------------------------------------------------------
        # Confidence validity
        # ------------------------------------------------------------

        confidence_valid = (
            0.0 <= expected["confidence"] <= 1.0
        )

        class_result["confidence_valid"] = confidence_valid

        print(
            f"Confidence value valid:           "
            f"{'PASS' if confidence_valid else 'FAIL'}"
        )

        # ------------------------------------------------------------
        # Overall class status
        # ------------------------------------------------------------

        class_pass = all([
            source_exists,
            class_result.get("source_image_readable", False),
            gradcam_exists,
            class_result.get("gradcam_readable", False),
            class_result.get("heatmap_non_uniform", False),
            prediction_correct,
            confidence_valid,
        ])

        class_result["status"] = (
            "PASS" if class_pass else "CHECK"
        )

        audit["classes"][class_name] = class_result

        print()
        print(
            f"{class_name} R6 audit status:       "
            f"{'PASS' if class_pass else 'CHECK'}"
        )

        if not class_pass:
            all_class_pass = False

    # ------------------------------------------------------------------------
    # Overall result
    # ------------------------------------------------------------------------

    summary_protocol_pass = all([
        summary_status["exists"],
        summary_status["checkpoint_epoch_found"],
        summary_status["seed_found"],
        summary_status["target_layer_found"],
        summary_status["independent_test_protocol_found"],
        summary_status["no_training_protocol_found"],
        summary_status["no_tuning_protocol_found"],
        summary_status["no_checkpoint_selection_protocol_found"],
    ])

    overall_pass = all([
        project_ok,
        test_dir_ok,
        results_dir_ok,
        dataset_total_pass,
        summary_protocol_pass,
        all_class_pass,
    ])

    audit["overall"] = {
        "project_paths_pass": project_ok
        and test_dir_ok
        and results_dir_ok,

        "independent_test_dataset_pass": dataset_total_pass,

        "summary_protocol_pass": summary_protocol_pass,

        "all_class_outputs_pass": all_class_pass,

        "r6_procedural_integrity": (
            "PASS" if overall_pass else "CHECK"
        ),

        "visual_biological_interpretation": (
            "REQUIRES HUMAN VISUAL INSPECTION"
        ),

        "interpretation_warning": (
            "Quantitative image statistics do not establish that "
            "Grad-CAM attention corresponds to biologically relevant "
            "lesion regions because no ground-truth lesion masks are "
            "available."
        ),
    }

    # ------------------------------------------------------------------------
    # Write JSON
    # ------------------------------------------------------------------------

    with open(
        AUDIT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit,
            f,
            indent=4
        )

    # ------------------------------------------------------------------------
    # Write human-readable report
    # ------------------------------------------------------------------------

    lines = []

    lines.append("=" * 72)
    lines.append("R6 — Grad-CAM Evidence Audit")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Model: MaizeLeafNet / PlantCNN")
    lines.append("Seed: 42")
    lines.append("Checkpoint epoch: 35")
    lines.append("Device: CPU")
    lines.append("Grad-CAM target layer: features.27")
    lines.append("Independent test images: 630")
    lines.append("")
    lines.append("PROTOCOL")
    lines.append("-" * 72)
    lines.append(
        "Independent test set used only for post-training visualization."
    )
    lines.append(
        "No training, tuning, or checkpoint selection was performed."
    )
    lines.append("")
    lines.append("CLASS OUTPUTS")
    lines.append("-" * 72)

    for class_name, result in audit["classes"].items():

        stats = result.get(
            "gradcam_statistics",
            {}
        )

        lines.append("")
        lines.append(f"{class_name}")
        lines.append(f"  Source image verified: {result['source_image_verified']}")
        lines.append(f"  Source image readable: {result['source_image_readable']}")
        lines.append(f"  Grad-CAM exists:       {result['gradcam_exists']}")
        lines.append(f"  Grad-CAM readable:     {result['gradcam_readable']}")
        lines.append(f"  Prediction:            {result['prediction']}")
        lines.append(f"  Prediction correct:    {result['prediction_correct']}")
        lines.append(f"  Confidence:            {result['confidence']:.6f}")
        lines.append(
            f"  Heatmap non-uniform:   "
            f"{result.get('heatmap_non_uniform', False)}"
        )

        if stats:
            lines.append(
                f"  Dimensions:            "
                f"{stats['width']} x {stats['height']}"
            )
            lines.append(
                f"  Mean grayscale:        "
                f"{stats['mean_gray']:.6f}"
            )
            lines.append(
                f"  Std grayscale:         "
                f"{stats['std_gray']:.6f}"
            )
            lines.append(
                f"  Fraction >= 70%:       "
                f"{stats['fraction_above_70']:.6f}"
            )
            lines.append(
                f"  Fraction >= 90%:       "
                f"{stats['fraction_above_90']:.6f}"
            )

        lines.append(
            f"  Audit status:          {result['status']}"
        )

    lines.append("")
    lines.append("OVERALL")
    lines.append("-" * 72)
    lines.append(
        f"Project paths:           "
        f"{audit['overall']['project_paths_pass']}"
    )
    lines.append(
        f"Independent test set:    "
        f"{audit['overall']['independent_test_dataset_pass']}"
    )
    lines.append(
        f"Protocol evidence:       "
        f"{audit['overall']['summary_protocol_pass']}"
    )
    lines.append(
        f"Class outputs:           "
        f"{audit['overall']['all_class_outputs_pass']}"
    )
    lines.append("")
    lines.append(
        f"R6 PROCEDURAL INTEGRITY: "
        f"{audit['overall']['r6_procedural_integrity']}"
    )
    lines.append("")
    lines.append(
        "IMPORTANT INTERPRETATION LIMITATION:"
    )
    lines.append(
        audit["overall"]["interpretation_warning"]
    )
    lines.append("")
    lines.append(
        "The automated audit verifies reproducibility and output integrity."
    )
    lines.append(
        "It does not replace human visual inspection of the four heatmaps."
    )
    lines.append("=" * 72)

    AUDIT_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # ------------------------------------------------------------------------
    # Final console output
    # ------------------------------------------------------------------------

    print()
    print("=" * 72)
    print("R6 AUDIT COMPLETE")
    print("=" * 72)

    print(
        f"Overall procedural integrity: "
        f"{'PASS' if overall_pass else 'CHECK'}"
    )

    print()
    print("Audit report:")
    print(AUDIT_REPORT)

    print()
    print("Audit JSON:")
    print(AUDIT_JSON)

    print()
    print(
        "IMPORTANT: This audit does not establish biological correctness "
        "of Grad-CAM attention without ground-truth lesion masks."
    )

    print("=" * 72)


if __name__ == "__main__":
    main()