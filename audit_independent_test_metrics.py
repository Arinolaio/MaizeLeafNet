from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIGURATION
# ============================================================

REPOSITORY_ROOT = Path(__file__).resolve().parent
csv_path = (
    REPOSITORY_ROOT
    / "experiments" / "train4v2_rerun_2026_08"
    / "independent_test" / "independent_test_predictions.csv"
)

classes = ["Blight", "Healthy", "Rust", "Spot"]


# ============================================================
# LOAD PREDICTIONS
# ============================================================

df = pd.read_csv(csv_path)

y_true = df["Actual"]
y_pred = df["Predicted"]


# ============================================================
# BASIC DATA INTEGRITY
# ============================================================

print("=" * 80)
print("MAIZELEAFNET v1.0 - INDEPENDENT TEST METRICS AUDIT")
print("=" * 80)

print(f"Rows                  : {len(df)}")
print(f"Columns               : {list(df.columns)}")

print("\nMissing values:")
print(df.isnull().sum())

print("\nUnique actual classes:")
print(sorted(y_true.unique()))

print("\nUnique predicted classes:")
print(sorted(y_pred.unique()))


# ============================================================
# PREDICTION CONSISTENCY
# ============================================================

correct = (y_true == y_pred).sum()
incorrect = (y_true != y_pred).sum()

print("\n" + "-" * 80)
print("PREDICTION CONSISTENCY")
print("-" * 80)

print(f"Correct predictions   : {correct}")
print(f"Incorrect predictions : {incorrect}")
print(f"Total                 : {len(df)}")
print(f"Correct + Incorrect   : {correct + incorrect}")


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

macro_precision = precision_score(
    y_true,
    y_pred,
    labels=classes,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    labels=classes,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=classes,
    average="macro",
    zero_division=0
)

weighted_precision = precision_score(
    y_true,
    y_pred,
    labels=classes,
    average="weighted",
    zero_division=0
)

weighted_recall = recall_score(
    y_true,
    y_pred,
    labels=classes,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    labels=classes,
    average="weighted",
    zero_division=0
)

balanced_accuracy = balanced_accuracy_score(
    y_true,
    y_pred
)


# ============================================================
# PRINT METRICS
# ============================================================

print("\n" + "-" * 80)
print("INDEPENDENT TEST METRICS")
print("-" * 80)

print(f"Accuracy              : {accuracy * 100:.4f}%")
print(f"Macro Precision       : {macro_precision * 100:.4f}%")
print(f"Macro Recall          : {macro_recall * 100:.4f}%")
print(f"Macro F1-score        : {macro_f1 * 100:.4f}%")
print(f"Weighted Precision    : {weighted_precision * 100:.4f}%")
print(f"Weighted Recall       : {weighted_recall * 100:.4f}%")
print(f"Weighted F1-score     : {weighted_f1 * 100:.4f}%")
print(f"Balanced Accuracy     : {balanced_accuracy * 100:.4f}%")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "-" * 80)
print("CLASSIFICATION REPORT")
print("-" * 80)

print(
    classification_report(
        y_true,
        y_pred,
        labels=classes,
        target_names=classes,
        digits=4,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=classes
)

print("-" * 80)
print("CONFUSION MATRIX")
print("-" * 80)

print("Rows = Actual")
print("Columns = Predicted\n")

print("              " + "".join(f"{c:>12}" for c in classes))

for i, cls in enumerate(classes):
    print(
        f"{cls:<12}"
        + "".join(f"{cm[i, j]:>12}" for j in range(len(classes)))
    )


# ============================================================
# FINAL AUDIT CHECKS
# ============================================================

print("\n" + "=" * 80)
print("AUDIT CHECKS")
print("=" * 80)

checks = {
    "Row count = 630": len(df) == 630,
    "No missing values": df.isnull().sum().sum() == 0,
    "All expected actual classes present":
        set(y_true.unique()) == set(classes),
    "All expected predicted classes present":
        set(y_pred.unique()) <= set(classes),
    "Correct + incorrect = total":
        correct + incorrect == len(df),
    "Confusion matrix total = total":
        cm.sum() == len(df),
    "Confusion matrix diagonal = correct":
        cm.trace() == correct,
}

all_passed = True

for name, passed in checks.items():
    status = "[OK]" if passed else "[ERROR]"
    print(f"{status} {name}")

    if not passed:
        all_passed = False


print("\n" + "=" * 80)

if all_passed:
    print("INDEPENDENT TEST METRICS AUDIT PASSED")
else:
    print("INDEPENDENT TEST METRICS AUDIT FAILED")

print("=" * 80)