"""
R1 — Perceptual Duplicate Audit
MaizeLeafNet reviewer revision

Purpose:
    Detect visually similar / near-duplicate images across the
    train, validation, and independent test partitions.

IMPORTANT:
    This script is READ-ONLY.
    It does not move, delete, rename, modify, or relabel any image.

Dataset:
    dataset/train
    dataset/val
    dataset/test

Authoritative experiment:
    train4v2_rerun_2026_08

Audit date:
    2026-08-25
"""

from pathlib import Path
import csv
import json
import time

from PIL import Image
import imagehash


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "dataset"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "revision_2026"
    / "01_perceptual_duplicate_audit"
    / "results"
)

PARTITIONS = {
    "train": DATASET_ROOT / "train",
    "val": DATASET_ROOT / "val",
    "test": DATASET_ROOT / "test",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

# Candidate thresholds.
#
# Smaller Hamming distance = more visually similar.
#
# These are screening thresholds, NOT proof of duplication.
PHASH_THRESHOLD = 8
DHASH_THRESHOLD = 8


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def get_class_from_path(image_path: Path, partition_root: Path) -> str:
    """
    Assumes:
        partition/
            ClassName/
                image.jpg
    """
    relative = image_path.relative_to(partition_root)

    if len(relative.parts) >= 2:
        return relative.parts[0]

    return "UNKNOWN"


def collect_images():
    records = []

    print("\nCollecting image files...")

    for partition, root in PARTITIONS.items():

        if not root.exists():
            raise FileNotFoundError(
                f"Dataset partition not found: {root}"
            )

        image_files = sorted(
            p for p in root.rglob("*")
            if is_image_file(p)
        )

        print(
            f"{partition:>5}: {len(image_files):>5} images"
        )

        for image_path in image_files:

            records.append(
                {
                    "partition": partition,
                    "class": get_class_from_path(
                        image_path,
                        root
                    ),
                    "path": str(
                        image_path.relative_to(PROJECT_ROOT)
                    ),
                }
            )

    return records


def calculate_hashes(records):
    print("\nCalculating perceptual hashes...")

    successful = []
    failed = []

    start_time = time.time()

    for index, record in enumerate(records, start=1):

        image_path = PROJECT_ROOT / record["path"]

        try:
            with Image.open(image_path) as img:

                # Convert to RGB so all image formats are handled
                # consistently.
                img = img.convert("RGB")

                phash = imagehash.phash(img)
                dhash = imagehash.dhash(img)

            record["phash"] = str(phash)
            record["dhash"] = str(dhash)

            successful.append(record)

        except Exception as exc:

            failed.append(
                {
                    "path": record["path"],
                    "partition": record["partition"],
                    "class": record["class"],
                    "error": str(exc),
                }
            )

        if index % 250 == 0 or index == len(records):
            print(
                f"Processed {index}/{len(records)} images"
            )

    elapsed = time.time() - start_time

    print(
        f"\nHash calculation completed in "
        f"{elapsed:.2f} seconds."
    )

    return successful, failed


def hash_to_int(hash_string: str) -> int:
    return int(hash_string, 16)


def find_near_duplicates(records):
    """
    Compare all image pairs.

    A pair is reported when BOTH:
        pHash distance <= PHASH_THRESHOLD
        dHash distance <= DHASH_THRESHOLD

    This conservative AND rule reduces false positives.
    """

    print("\nComparing perceptual hashes...")
    print(
        f"pHash threshold : <= {PHASH_THRESHOLD}"
    )
    print(
        f"dHash threshold : <= {DHASH_THRESHOLD}"
    )

    results = []

    total = len(records)

    for i in range(total):

        record_a = records[i]

        phash_a = hash_to_int(record_a["phash"])
        dhash_a = hash_to_int(record_a["dhash"])

        for j in range(i + 1, total):

            record_b = records[j]

            phash_b = hash_to_int(record_b["phash"])
            dhash_b = hash_to_int(record_b["dhash"])

            phash_distance = (
                phash_a ^ phash_b
            ).bit_count()

            if phash_distance > PHASH_THRESHOLD:
                continue

            dhash_distance = (
                dhash_a ^ dhash_b
            ).bit_count()

            if dhash_distance > DHASH_THRESHOLD:
                continue

            results.append(
                {
                    "partition_a": record_a["partition"],
                    "class_a": record_a["class"],
                    "image_a": record_a["path"],
                    "partition_b": record_b["partition"],
                    "class_b": record_b["class"],
                    "image_b": record_b["path"],
                    "phash_distance": phash_distance,
                    "dhash_distance": dhash_distance,
                    "cross_partition": (
                        record_a["partition"]
                        != record_b["partition"]
                    ),
                    "cross_class": (
                        record_a["class"]
                        != record_b["class"]
                    ),
                }
            )

        if (i + 1) % 250 == 0 or i == total - 1:
            print(
                f"Compared image {i + 1}/{total}"
            )

    return results


def write_hash_inventory(records):
    output_file = OUTPUT_DIR / "image_hash_inventory.csv"

    fieldnames = [
        "partition",
        "class",
        "path",
        "phash",
        "dhash",
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for record in records:
            writer.writerow(
                {
                    key: record[key]
                    for key in fieldnames
                }
            )

    return output_file


def write_failures(failures):
    output_file = OUTPUT_DIR / "hash_failures.csv"

    fieldnames = [
        "partition",
        "class",
        "path",
        "error",
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for failure in failures:
            writer.writerow(failure)

    return output_file


def write_duplicate_report(results):
    output_file = (
        OUTPUT_DIR
        / "perceptual_similarity_candidates.csv"
    )

    fieldnames = [
        "partition_a",
        "class_a",
        "image_a",
        "partition_b",
        "class_b",
        "image_b",
        "phash_distance",
        "dhash_distance",
        "cross_partition",
        "cross_class",
    ]

    # Sort strongest similarities first.
    results = sorted(
        results,
        key=lambda x: (
            x["phash_distance"],
            x["dhash_distance"],
        )
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:
            writer.writerow(result)

    return output_file


def create_summary(records, failures, results):
    cross_partition = [
        r for r in results
        if r["cross_partition"]
    ]

    cross_class = [
        r for r in results
        if r["cross_class"]
    ]

    train_val = [
        r for r in results
        if {
            r["partition_a"],
            r["partition_b"],
        } == {"train", "val"}
    ]

    train_test = [
        r for r in results
        if {
            r["partition_a"],
            r["partition_b"],
        } == {"train", "test"}
    ]

    val_test = [
        r for r in results
        if {
            r["partition_a"],
            r["partition_b"],
        } == {"val", "test"}
    ]

    summary = {
        "experiment": "R1_perceptual_duplicate_audit",
        "date": "2026-08-25",
        "authoritative_experiment": (
            "train4v2_rerun_2026_08"
        ),
        "dataset_root": str(
            DATASET_ROOT.relative_to(PROJECT_ROOT)
        ),
        "images_scanned": len(records),
        "hash_failures": len(failures),
        "phash_threshold": PHASH_THRESHOLD,
        "dhash_threshold": DHASH_THRESHOLD,
        "candidate_pairs_total": len(results),
        "cross_partition_candidates": len(
            cross_partition
        ),
        "cross_class_candidates": len(
            cross_class
        ),
        "train_val_candidates": len(train_val),
        "train_test_candidates": len(train_test),
        "val_test_candidates": len(val_test),
        "read_only": True,
        "dataset_modified": False,
    }

    output_file = OUTPUT_DIR / "audit_summary.json"

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    return output_file


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("R1 — PERCEPTUAL DUPLICATE AUDIT")
    print("MaizeLeafNet Reviewer Revision")
    print("=" * 70)

    print(f"\nProject root:")
    print(PROJECT_ROOT)

    print(f"\nDataset root:")
    print(DATASET_ROOT)

    print(
        "\nIMPORTANT: This audit is READ-ONLY."
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. Collect images
    # --------------------------------------------------------

    records = collect_images()

    print(
        f"\nTotal images discovered: {len(records)}"
    )

    # --------------------------------------------------------
    # 2. Calculate hashes
    # --------------------------------------------------------

    hashed_records, failures = calculate_hashes(
        records
    )

    # --------------------------------------------------------
    # 3. Save hash inventory
    # --------------------------------------------------------

    hash_file = write_hash_inventory(
        hashed_records
    )

    failure_file = write_failures(
        failures
    )

    # --------------------------------------------------------
    # 4. Find perceptual similarity candidates
    # --------------------------------------------------------

    similarity_results = find_near_duplicates(
        hashed_records
    )

    # --------------------------------------------------------
    # 5. Save candidate report
    # --------------------------------------------------------

    similarity_file = write_duplicate_report(
        similarity_results
    )

    # --------------------------------------------------------
    # 6. Save summary
    # --------------------------------------------------------

    summary_file = create_summary(
        hashed_records,
        failures,
        similarity_results
    )

    # --------------------------------------------------------
    # 7. Console summary
    # --------------------------------------------------------

    cross_partition = [
        r for r in similarity_results
        if r["cross_partition"]
    ]

    cross_class = [
        r for r in similarity_results
        if r["cross_class"]
    ]

    print("\n" + "=" * 70)
    print("AUDIT COMPLETE")
    print("=" * 70)

    print(
        f"\nImages successfully hashed : "
        f"{len(hashed_records)}"
    )

    print(
        f"Hash failures              : "
        f"{len(failures)}"
    )

    print(
        f"Similarity candidates      : "
        f"{len(similarity_results)}"
    )

    print(
        f"Cross-partition candidates : "
        f"{len(cross_partition)}"
    )

    print(
        f"Cross-class candidates     : "
        f"{len(cross_class)}"
    )

    print("\nOutput files:")

    print(
        f"  {hash_file.relative_to(PROJECT_ROOT)}"
    )

    print(
        f"  {failure_file.relative_to(PROJECT_ROOT)}"
    )

    print(
        f"  {similarity_file.relative_to(PROJECT_ROOT)}"
    )

    print(
        f"  {summary_file.relative_to(PROJECT_ROOT)}"
    )

    print("\nDataset modification:")
    print("  NONE — read-only audit")


if __name__ == "__main__":
    main()