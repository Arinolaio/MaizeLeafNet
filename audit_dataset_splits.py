from pathlib import Path
import hashlib

# ============================================================
# CONFIGURATION
# ============================================================

# Repository root: this script is stored at the repository root.
PROJECT = Path(__file__).resolve().parent

DATASET = PROJECT / "dataset"

SPLITS = {
    "train": DATASET / "train",
    "val": DATASET / "val",
    "test": DATASET / "test",
}

EXPECTED_CLASSES = [
    "Blight",
    "Healthy",
    "Rust",
    "Spot",
]

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


# ============================================================
# HASH FUNCTION
# ============================================================

def file_hash(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


# ============================================================
# COLLECT FILES
# ============================================================

files = {}

for split_name, split_path in SPLITS.items():

    print("=" * 80)
    print(f"{split_name.upper()} DATASET")
    print("=" * 80)

    if not split_path.exists():
        print(f"[ERROR] Directory does not exist: {split_path}")
        continue

    files[split_name] = []

    total = 0

    for cls in EXPECTED_CLASSES:

        class_dir = split_path / cls

        if not class_dir.exists():
            print(f"[ERROR] Missing class directory: {class_dir}")
            continue

        class_files = [
            p for p in class_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in VALID_EXTENSIONS
        ]

        print(f"{cls:<12}: {len(class_files):>5}")

        total += len(class_files)

        for p in class_files:
            files[split_name].append(p)

    print(f"{'TOTAL':<12}: {total:>5}")
    print()


# ============================================================
# HASH ALL IMAGES
# ============================================================

print("=" * 80)
print("COMPUTING SHA-256 HASHES")
print("=" * 80)

hashes = {}

for split_name, split_files in files.items():

    print(f"\nProcessing {split_name}: {len(split_files)} files")

    hashes[split_name] = {}

    for i, path in enumerate(split_files, start=1):

        digest = file_hash(path)

        hashes[split_name].setdefault(
            digest, []
        ).append(path)

        if i % 500 == 0:
            print(f"  Processed {i}/{len(split_files)}")


# ============================================================
# WITHIN-SPLIT DUPLICATES
# ============================================================

print("\n" + "=" * 80)
print("WITHIN-SPLIT DUPLICATE AUDIT")
print("=" * 80)

all_passed = True

for split_name, split_hashes in hashes.items():

    duplicates = {
        h: paths
        for h, paths in split_hashes.items()
        if len(paths) > 1
    }

    duplicate_count = sum(
        len(paths) - 1
        for paths in duplicates.values()
    )

    if duplicate_count == 0:
        print(f"[OK] {split_name}: no exact duplicate image contents")
    else:
        print(
            f"[ERROR] {split_name}: "
            f"{duplicate_count} duplicate file contents detected"
        )

        all_passed = False


# ============================================================
# CROSS-SPLIT DUPLICATES
# ============================================================

print("\n" + "=" * 80)
print("CROSS-SPLIT DUPLICATE AUDIT")
print("=" * 80)

split_names = list(hashes.keys())

for i in range(len(split_names)):

    for j in range(i + 1, len(split_names)):

        a = split_names[i]
        b = split_names[j]

        common_hashes = (
            set(hashes[a].keys())
            &
            set(hashes[b].keys())
        )

        if not common_hashes:

            print(
                f"[OK] {a} vs {b}: "
                "no exact duplicate image contents"
            )

        else:

            print(
                f"[ERROR] {a} vs {b}: "
                f"{len(common_hashes)} duplicated image contents"
            )

            all_passed = False

            for digest in common_hashes:

                print(f"\n  Hash: {digest}")

                print(f"  {a}:")

                for p in hashes[a][digest]:
                    print(f"    {p}")

                print(f"  {b}:")

                for p in hashes[b][digest]:
                    print(f"    {p}")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("DATASET SPLIT AUDIT SUMMARY")
print("=" * 80)

if all_passed:
    print("[PASSED] No exact duplicate image contents detected")
    print("[PASSED] Dataset split integrity check")
else:
    print("[FAILED] Duplicate image contents detected")

print("=" * 80)