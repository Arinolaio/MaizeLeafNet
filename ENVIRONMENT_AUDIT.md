# MaizeLeafNet environment audit record

**Recorded:** 21 December 2026  
**Python:** 3.11.8  
**Interpreter:** `(absolute interpreter path omitted for privacy)`  
**Platform/runtime:** Windows; CPU-only PyTorch; CUDA unavailable.

| Distribution | Verified version |
|---|---:|
| torch | 2.11.0+cpu |
| torchvision | 0.26.0+cpu |
| numpy | 2.4.4 |
| scikit-learn | 1.8.0 |
| scipy | 1.17.1 |
| pandas | 3.0.2 |
| Pillow | 12.2.0 |
| matplotlib | 3.10.9 |
| ImageHash | 4.3.2 |

Versions were reported by the author after running import/version checks in the identified interpreter. The complete `pip freeze` inventory was saved locally by the author as `Desktop\MaizeLeafNet_requirements_audit.txt`, but its full contents were not supplied for this package update. Therefore, this record lists the verified direct dependencies relevant to imports in the curated scripts; it is not a full environment lockfile.

**Historical provenance limitation:** this inventory establishes the current environment on 21 December 2026. It does not independently prove that these exact package versions were used in every original experiment. Historical run logs or environment snapshots would be needed for that claim.

**Safety:** no training, evaluation, inference, checkpoint loading/deserialization, or dataset access was performed for this environment-record update. No original project files were modified.
