import json
from pathlib import Path
from datetime import datetime

# ============================================================
# MAIZELEAFNET BASELINE PROFILE AUDIT
# READ-ONLY: NO TRAINING, MODEL LOADING OR INFERENCE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PROFILE_DIR = (
    PROJECT_ROOT
    / "revision_2026"
    / "02_baseline_profiling"
    / "results"
)

REPORT_ROOT = PROJECT_ROOT / "audit_reports" / "baseline_profile"

REPORT_ROOT.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    REPORT_ROOT / "maizeleafnet_baseline_profile_audit.txt"
)

TARGET_FILE = PROFILE_DIR / "baseline_profile.json"

# Fields relevant to computational profiling
KEYWORDS = [
    "parameter", "params", "flop", "mac",
    "memory", "ram", "peak", "latency",
    "inference", "time", "timing", "cpu",
    "gpu", "device", "batch", "warmup",
    "repeat", "iteration", "input_size",
    "image_size", "preprocess", "forward",
    "throughput", "fps", "storage",
    "model_size", "precision"
]

lines = []


def log(message=""):
    print(message)
    lines.append(str(message))


def inspect_json_value(value, prefix="", depth=0):
    """Print relevant JSON fields without loading any models."""

    if depth > 12:
        return

    if isinstance(value, dict):
        for key, item in value.items():
            current = f"{prefix}.{key}" if prefix else str(key)

            if any(word in str(key).lower() for word in KEYWORDS):
                log(f"{current}: {item}")

            if isinstance(item, (dict, list)):
                inspect_json_value(item, current, depth + 1)

    elif isinstance(value, list):
        for index, item in enumerate(value):
            if isinstance(item, (dict, list)):
                inspect_json_value(
                    item,
                    f"{prefix}[{index}]",
                    depth + 1
                )


log("=" * 75)
log("MAIZELEAFNET BASELINE PROFILE AUDIT")
log("=" * 75)

log(f"Audit date: {datetime.now().isoformat()}")
log(f"Project root: {PROJECT_ROOT}")
log(f"Profile directory: {PROFILE_DIR}")

log("\nSAFETY SETTINGS")
log("-" * 75)
log("Training performed: NO")
log("Model loading: DISABLED")
log("Checkpoint deserialization: DISABLED")
log("Inference performed: NO")
log("Dataset images inspected: NO")
log("Project files modified: NO")
log("Audit output location: Outside project data")

# ------------------------------------------------------------
# 1. Verify target file
# ------------------------------------------------------------

log("\n1. TARGET PROFILE FILE")
log("-" * 75)

if not TARGET_FILE.exists():
    log("STATUS: baseline_profile.json NOT FOUND")
else:
    log(f"STATUS: FOUND")
    log(f"File: {TARGET_FILE}")
    log(f"Size: {TARGET_FILE.stat().st_size:,} bytes")
    log(
        "Last modified: "
        + datetime.fromtimestamp(
            TARGET_FILE.stat().st_mtime
        ).isoformat()
    )

    try:
        with TARGET_FILE.open(
            "r", encoding="utf-8"
        ) as file:
            data = json.load(file)

        log("\n2. RELEVANT PROFILE FIELDS")
        log("-" * 75)

        inspect_json_value(data)

        log("\n3. COMPLETE JSON STRUCTURE")
        log("-" * 75)

        complete_json = json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        )

        log(complete_json)

    except Exception as error:
        log(f"ERROR READING JSON: {error}")

# ------------------------------------------------------------
# 2. Inventory neighbouring profile records
# ------------------------------------------------------------

log("\n4. OTHER FILES IN BASELINE PROFILING DIRECTORY")
log("-" * 75)

if PROFILE_DIR.exists():

    for path in sorted(PROFILE_DIR.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".json", ".txt", ".csv", ".log"
        }:
            continue

        log(
            f"{path.relative_to(PROFILE_DIR)} "
            f"({path.stat().st_size:,} bytes)"
        )

else:
    log("Profile directory does not exist.")

# ------------------------------------------------------------
# 3. Save audit report
# ------------------------------------------------------------

OUTPUT_FILE.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("AUDIT COMPLETED")
print("=" * 75)
print(f"Report saved to:\n{OUTPUT_FILE}")