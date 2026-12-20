# rowmetrics — row-level evaluation of crop-row detectors

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25423572.svg)](https://doi.org/10.5281/zenodo.25423572)

Project page: https://engjpaiva.github.io/rowmetrics

Code, results and figures for the manuscript *"Evaluating crop-row detectors for robot navigation:
a representation-agnostic, row-level protocol"* (J.P. Paiva, A. Scavarda; under review).

The protocol converts any detector output — bounding boxes, instance masks,
semantic masks or polylines — into row centrelines, normalises distances by
the local row spacing s(y), matches predicted and reference rows one to one
(Hungarian matching, tolerance τ = 0.25 · s) and reports:

| Metric | Meaning |
| --- | --- |
| Row-F1 (precision, recall) | rows found, micro-averaged over the dataset |
| CRDA | crop row detection accuracy (Vidović et al., 2016), σ = τ |
| CLD | mean centreline deviation of matched rows, fraction of s |
| Coverage | fraction of each reference row's length that is matched |
| Split / merge | rows broken into several predictions / predictions spanning several rows |
| RCE | row-count error |

It also measures the **representation ceiling**: the score of the reference
annotation itself converted into each representation.

## Layout

```
src/rowmetrics.py            the protocol (conversion, local spacing, matching, metrics)
tests/test_rowmetrics.py     unit test of the protocol on 10 synthetic scenarios
tests/test_components.py     unit tests of CRDA, local spacing s(y), the scanline tracker and polylines
scripts/eval_yolo_export.py  sorghum (UAV, YOLO boxes) evaluation
scripts/crdld_to_yoloseg.py  CRDLD LabelMe polylines -> YOLO-seg dataset (label width option)
scripts/eval_crdld.py        CRDLD evaluation for yoloseg | semantic | lines predictions
scripts/analyze_crdld.py     method comparison, bootstrap CIs, Kendall tau
scripts/tau_sensitivity.py   tolerance sensitivity
scripts/nav_eval.py          downstream navigation-line validation
scripts/crda_injection.py    false-row injection and fixed-N CRDA (Table 8, Fig. 3; results/crda_injection.json)
scripts/nav_validity.py      first version of the equivalence and agreement analyses (superseded by nav_validity3/4; kept for the record)
scripts/nav_validity2.py     strict-failure McNemar tests, margin sensitivity, 7/10-model tau (Tables 10-11)
scripts/nav_extra.py         box representation and representation ceilings (Tables 6, 7, 10)
scripts/nav_sim.py           closed-loop pure-pursuit simulation (Table 12, Fig. 5)
scripts/nav_validity3.py     failure-rate intervals, full equivalence rule, Table 11 ranks and pairs, simulation variants
scripts/fig4_agreement.py    Fig. 4, metric-navigation agreement with bootstrap intervals
scripts/fig6_examples.py     Fig. 6, example CRDLD images (needs the three CRDLD test images)
scripts/sam_order_check.py   SAM 2 sensitivity to the order of overlapping masks (Section 6.3)
scripts/nav_validity4.py     own-width pixel IoU, leave-one-out and bootstrap tau differences, wrong-row counts, equivalence on all images (Section 5.7)
scripts/nav_independent.py   navigation line fitted without the protocol (Section 5.9, Table 13)
scripts/perimage_corr.py     within-model per-image correlations and mAP ranks (Section 5.7)
scripts/rosario_eval.py      detectors on real robot sequences, Rosario dataset (Section 5.10, Table 14)
notebooks/colab_rosario.ipynb   Colab notebook that runs the detectors on the Rosario robot frames
scripts/min_overlap_sensitivity.py  minimum-overlap sensitivity (Section 5.6)
results/                     JSON results used in the paper
figures/                     Figures 1-6 and graphical abstract (Mermaid source, SVG, PNG; Figs. 4 and 6 drawn by their scripts)
data/sorghum_predictions/    YOLO11s predictions and labels for the sorghum test/valid sets
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests
```

```python
import sys; sys.path.insert(0, "src")
from rowmetrics import rows_from_boxes, rows_from_polylines, row_level_eval
ref  = rows_from_polylines(reference_polylines, half_width=12)
pred = rows_from_boxes(predicted_boxes, gap=0.5 * spacing)
m = row_level_eval(pred, ref, tau=0.25)   # local spacing s(y) by default
print(m["row_f1"], m["crda"], m["coverage"])
```

## Reproducing the paper

Scripts read their inputs from the folder given by the environment variable
`ROWMETRICS_DATA` (default `./data`):

* `crdld/labels` — CRDLD LabelMe annotations (https://github.com/JunfengGaolab/CropRowDetection, de Silva et al., 2024)
* `crdld_export2/`, `crdld_export3/`, `hough_tuned_f1/` — model predictions on the CRDLD test set
  (archived on Zenodo, v2.0: https://doi.org/10.5281/zenodo.25389982)
* `sorghum_export/` — included here as `data/sorghum_predictions`

```bash
export ROWMETRICS_DATA=/path/to/data
python scripts/analyze_crdld.py
python scripts/tau_sensitivity.py
python scripts/nav_eval.py
python scripts/crda_injection.py
python scripts/nav_validity.py
python scripts/nav_validity2.py
python scripts/nav_extra.py
python scripts/nav_sim.py
python scripts/nav_validity3.py
python scripts/nav_validity4.py   # needs $ROWMETRICS_DATA (CRDLD predictions)
python scripts/nav_independent.py
python scripts/perimage_corr.py
python scripts/rosario_eval.py
```

Models were trained in Google Colab (T4) with Ultralytics 8.4.242 (100-epoch retrains: 8.4.244; seed 0,
deterministic) and segmentation_models_pytorch; SAM 2.1 used the Ultralytics
checkpoint `sam2.1_b.pt`.

## Datasets

* Sorghum crop-line detection dataset (Kaggle, G.F. Carvalho).
* CRDLD v3 (de Silva et al., 2024), sugar beet and maize.

## Licence

MIT — see `LICENSE`. Please cite the paper and this software:
Paiva, J.P., 2026. rowmetrics: row-level evaluation of crop-row detectors (v1.6). Zenodo. https://doi.org/10.5281/zenodo.25423572
