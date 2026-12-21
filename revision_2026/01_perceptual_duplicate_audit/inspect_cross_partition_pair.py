"""
R1 — Cross-Partition Near-Duplicate Inspection
MaizeLeafNet reviewer revision

Purpose:
    Perform a detailed read-only comparison of the one
    cross-partition perceptual-similarity candidate detected
    during R1.

Files compared:
    Validation:
        dataset/val/Healthy/Corn_Health (1113).jpg

    Test:
        dataset/test/Healthy/Corn_Health (964).jpg

IMPORTANT:
    This script does NOT modify, move, rename, delete,
    or overwrite either image.
"""

from pathlib import Path
import hashlib
import json

from PIL import Image, ImageChops, ImageStat
import imagehash


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VAL_IMAGE = (
    PROJECT_ROOT
    / "dataset"
    / "val"
    / "Healthy"
    / "Corn_Health (1113).jpg"
)

TEST_IMAGE = (
    PROJECT_ROOT
    / "dataset"
    / "test"
    / "Healthy"
    / "Corn_Health (964).jpg"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "revision_2026"
    / "01_perceptual_duplicate_audit"
    / "results"
)

OUTPUT_FILE = OUTPUT_DIR / "cross_partition_pair_inspection.json"


# ============================================================
# FUNCTIONS
# ============================================================

def sha256_file(path: Path) -> str:

    sha256 = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


def image_metadata(path: Path):

    with Image.open(path) as img:

        return {
            "filename": path.name,
            "relative_path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "file_size_bytes": path.stat().st_size,
            "format": img.format,
            "mode": img.mode,
            "width": img.width,
            "height": img.height,
            "sha256": sha256_file(path),
            "phash": str(
                imagehash.phash(img.convert("RGB"))
            ),
            "dhash": str(
                imagehash.dhash(img.convert("RGB"))
            ),
            "average_hash": str(
                imagehash.average_hash(
                    img.convert("RGB")
                )
            ),
        }


def hamming_distance(hash_a, hash_b):

    return int(hash_a - hash_b)

def pixel_comparison(path_a: Path, path_b: Path):

    with Image.open(path_a) as img_a:
        with Image.open(path_b) as img_b:

            img_a = img_a.convert("RGB")
            img_b = img_b.convert("RGB")

            # Standardize both images to exactly the same
            # dimensions for pixel-level comparison.
            size = (224, 224)

            img_a = img_a.resize(
                size,
                Image.Resampling.LANCZOS
            )

            img_b = img_b.resize(
                size,
                Image.Resampling.LANCZOS
            )

            difference = ImageChops.difference(
                img_a,
                img_b
            )

            stat = ImageStat.Stat(
                difference
            )

            mean_absolute_difference = (
                sum(stat.mean) / len(stat.mean)
            )

            rms_difference = (
                sum(stat.rms) / len(stat.rms)
            )

            extrema = difference.getextrema()

            max_difference = max(
                high
                for _, high in extrema
            )

            return {
                "comparison_size": "224x224",
                "mean_absolute_pixel_difference":
                    float(mean_absolute_difference),
                "rms_pixel_difference":
                    float(rms_difference),
                "maximum_pixel_difference":
                    int(max_difference),
                "identical_after_resize":
                    bool(mean_absolute_difference == 0.0),
            }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("R1 — CROSS-PARTITION NEAR-DUPLICATE INSPECTION")
    print("=" * 70)

    print("\nIMPORTANT: READ-ONLY INSPECTION")
    print("No dataset files will be modified.")

    # --------------------------------------------------------
    # Verify files exist
    # --------------------------------------------------------

    if not VAL_IMAGE.exists():
        raise FileNotFoundError(
            f"Validation image not found:\n{VAL_IMAGE}"
        )

    if not TEST_IMAGE.exists():
        raise FileNotFoundError(
            f"Test image not found:\n{TEST_IMAGE}"
        )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    print("\nReading image metadata...")

    val_metadata = image_metadata(
        VAL_IMAGE
    )

    test_metadata = image_metadata(
        TEST_IMAGE
    )

    # --------------------------------------------------------
    # Hash distances
    # --------------------------------------------------------

    val_phash = imagehash.phash(
        Image.open(VAL_IMAGE).convert("RGB")
    )

    test_phash = imagehash.phash(
        Image.open(TEST_IMAGE).convert("RGB")
    )

    val_dhash = imagehash.dhash(
        Image.open(VAL_IMAGE).convert("RGB")
    )

    test_dhash = imagehash.dhash(
        Image.open(TEST_IMAGE).convert("RGB")
    )

    val_ahash = imagehash.average_hash(
        Image.open(VAL_IMAGE).convert("RGB")
    )

    test_ahash = imagehash.average_hash(
        Image.open(TEST_IMAGE).convert("RGB")
    )

    hash_distances = {
        "phash_hamming_distance":
            hamming_distance(
                val_phash,
                test_phash
            ),

        "dhash_hamming_distance":
            hamming_distance(
                val_dhash,
                test_dhash
            ),

        "average_hash_hamming_distance":
            hamming_distance(
                val_ahash,
                test_ahash
            ),
    }

    # --------------------------------------------------------
    # Pixel comparison
    # --------------------------------------------------------

    print(
        "\nPerforming standardized pixel comparison..."
    )

    pixel_results = pixel_comparison(
        VAL_IMAGE,
        TEST_IMAGE
    )

    # --------------------------------------------------------
    # Construct report
    # --------------------------------------------------------

    report = {
        "experiment":
            "R1_cross_partition_pair_inspection",

        "authoritative_experiment":
            "train4v2_rerun_2026_08",

        "read_only":
            True,

        "dataset_modified":
            False,

        "validation_image":
            val_metadata,

        "test_image":
            test_metadata,

        "hash_distances":
            hash_distances,

        "pixel_comparison":
            pixel_results,
    }

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PAIR INSPECTION RESULTS")
    print("=" * 70)

    print("\nVALIDATION IMAGE")
    print(
        f"  File:       {val_metadata['filename']}"
    )
    print(
        f"  Dimensions: "
        f"{val_metadata['width']} x "
        f"{val_metadata['height']}"
    )
    print(
        f"  Size:       "
        f"{val_metadata['file_size_bytes']:,} bytes"
    )
    print(
        f"  SHA-256:    {val_metadata['sha256']}"
    )

    print("\nTEST IMAGE")
    print(
        f"  File:       {test_metadata['filename']}"
    )
    print(
        f"  Dimensions: "
        f"{test_metadata['width']} x "
        f"{test_metadata['height']}"
    )
    print(
        f"  Size:       "
        f"{test_metadata['file_size_bytes']:,} bytes"
    )
    print(
        f"  SHA-256:    {test_metadata['sha256']}"
    )

    print("\nPERCEPTUAL HASH DISTANCES")

    print(
        f"  pHash distance: "
        f"{hash_distances['phash_hamming_distance']}"
    )

    print(
        f"  dHash distance: "
        f"{hash_distances['dhash_hamming_distance']}"
    )

    print(
        f"  Average-hash distance: "
        f"{hash_distances['average_hash_hamming_distance']}"
    )

    print("\nPIXEL COMPARISON")

    print(
        f"  Mean absolute pixel difference: "
        f"{pixel_results['mean_absolute_pixel_difference']:.4f}"
    )

    print(
        f"  RMS pixel difference: "
        f"{pixel_results['rms_pixel_difference']:.4f}"
    )

    print(
        f"  Maximum pixel difference: "
        f"{pixel_results['maximum_pixel_difference']}"
    )

    print(
        f"  Identical after resize: "
        f"{pixel_results['identical_after_resize']}"
    )

    print("\nReport saved to:")

    print(
        f"  {OUTPUT_FILE.relative_to(PROJECT_ROOT)}"
    )

    print("\nDataset modification: NONE")


if __name__ == "__main__":
    main()