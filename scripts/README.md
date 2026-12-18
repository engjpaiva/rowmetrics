# Which script produces which result

All scripts read their inputs from `$ROWMETRICS_DATA` (default `./data`).
CRDLD predictions are archived on Zenodo (`rowmetrics_crdld_predictions.zip`,
https://doi.org/10.5281/zenodo.25389982, v2.0); unzip both archives of that record into `$ROWMETRICS_DATA`.

| Paper item | Script | Output |
| --- | --- | --- |
| Table 4 (sorghum box vs row metrics) | `eval_yolo_export.py` | console |
| Tables 6, 7 (ceilings, method comparison, bootstrap CIs, Kendall tau) | `analyze_crdld.py` | `results/crdld_summary.json` |
| Table 8, Fig. 3 (CRDA with false rows, fixed-N CRDA) | `crda_injection.py` | console |
| Table 9 (tolerance sensitivity) | `tau_sensitivity.py` | `results/tau_sens.json` |
| Section 5.6 (minimum-overlap sensitivity) | `min_overlap_sensitivity.py` | `results/min_overlap.json` |
| Per-image navigation errors | `nav_eval.py` | `results/nav_results.json` |
| Tables 10, 11, Fig. 4 (failure criteria, equivalence, rank and pairwise agreement) | `nav_validity.py` | `results/nav_validity.json` |
| CRDLD conversion to YOLO-seg with a chosen label width | `crdld_to_yoloseg.py` | dataset folders |

Model training (YOLO11, YOLO11-seg, U-Net), SAM 2 prompting and the ExG + Hough
pipeline ran in Google Colab; the notebook is in `notebooks/` once added.

Requires Python >= 3.12 (nested f-strings in `eval_yolo_export.py`).
