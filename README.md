# Prediction of Railway Track Geometry with Machine Learning

Research repository accompanying the master's thesis **Analýza a predikce závad geometrické polohy koleje s využitím strojového učení** (University of Ostrava).

The method combines geodetic measurements and tamping-machine records to identify segments at increased risk of failing a later experimental geometry criterion. It is a research prototype for diagnostic support, not a substitute for mandatory inspections, technical assessment or safety-critical decisions.

## Data and target

Four tracks K1–K4 from a single construction site (Mstětice), 7,312 segments on a 0.25 m grid. G1–G3 and D1–D2 provide predictors; G4 supplies only the supervised target and evaluation. `Pos_m` is a metadata/alignment variable, not a predictor. The final experiment retains the same archived labels `Y_OK` (0 = risk, 1 = compliant with the selected criterion). The reproducible reference scenario T0 = (-20, +10, -10, +10) mm (vertical lower/upper, lateral lower/upper) matches all stored labels. It does not uniquely identify historical bounds and is not a set of normative tolerances. Changing the geometric criterion requires new labels and training/validation, not just changing the decision threshold.

## Final controlled experiment (thesis chapters 4, 6, 7)

- V1: 44 predictors + IF_score; I: 58 + IF_score; V2: 62 + IF_score.
- V2 separates recorded machine correction, measured geometric change and their mismatch; relative mismatch is undefined for correction magnitude below 3 mm. Small corrections have a separate flag.
- Leave-one-track-out (LOCO 3+1), four folds, Random Forest and Gradient Boosting, 24 runs. Same target, folds and model settings; risk threshold 0.5. Median imputation and Isolation Forest fit on training tracks only. IF_score is recomputed separately for each representation.
- The original Orange workflow and 1+1 validation are historical development material, not the authoritative final comparison.

| Model | Representation | Mean MCC | Mean ROC AUC | Mean recall | Mean specificity |
|---|---|---:|---:|---:|---:|
| RF | V1 | 0.233 | 0.655 | 0.305 | 0.859 |
| RF | I | 0.213 | 0.628 | 0.190 | 0.960 |
| RF | V2 | 0.258 | 0.638 | 0.261 | 0.948 |
| GB | V1 | 0.217 | 0.582 | 0.277 | 0.854 |
| GB | I | 0.174 | 0.543 | 0.260 | 0.869 |
| GB | V2 | 0.150 | 0.566 | 0.258 | 0.851 |

These are unweighted means over four test tracks. RF V2 reduces false positives from 953 to 325 compared with RF V1 but captures only 331 of 1,438 risk segments (pooled recall 23.0%). It does not establish universal superiority. The constant compliant baseline correctly classifies 5,874/7,312 segments but identifies no risk segments. The four tracks were used during development; this is not independent validation on another site. No causal inference or economic savings are established.

## Repository guide

| Path | Role |
|---|---|
| `experiment_C_*.py`, `experiment_D_*.py`, `experiment_E_*.py` | Historical differential features, expected response regression and diagnostic states |
| `audit_F_*.py`, `audit_G_*.py` | Residual diagnostics and sign convention |
| `experiment_H_*.py`, `experiment_I_*.py` | Revised feature experiments |
| `analyza_residui_K1_K4.py`, `audit_rezidui_koleje.py` | Supplementary residual analysis |
| `priprava_dat_v2_pro_Orange.py` | Rebuild V2 features |
| `Experiment_D/` | Selected historical aggregate outputs; local private input location |
| `Finalni_srovnani/` | Authoritative comparison, archived metrics, features, protocol and plots |
| `scripty_V1/`, `DP_Liskovsky_Predikce_orange.ows` (existing repository) | Historical V1 preprocessing and Orange workflow |

## Reproduction

Use Python 3.13 (the package versions in `requirements.txt` match the three libraries recorded in the final protocol; openpyxl and matplotlib are auxiliary pins). From repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux/macOS: use `python3 -m venv .venv` and `source .venv/bin/activate` instead.

The original inputs are not included in this public update. Authorized users must supply them as described in [Experiment_D/README.md](Experiment_D/README.md). Work in a local copy to preserve archived outputs. To reproduce V2 and the final comparison:

```bash
python priprava_dat_v2_pro_Orange.py --slozka Experiment_D
python Finalni_srovnani/srovnani_V1_I_V2.py --out reprodukce/finalni
```

Alternatively use the original V2 exports and skip the first command. Compare input hashes and outputs with the archived [protocol](Finalni_srovnani/vystupy/protokol.json) and metrics. To draw plots from the archived metrics:

```bash
python Finalni_srovnani/vytvor_grafy.py
```

For details, see [Finalni_srovnani/README.md](Finalni_srovnani/README.md). Historical CSVs use semicolons and decimal commas where applicable; final CSVs use commas and decimal points. Historical scripts have portable local paths, except the byte-preserved experiment I (use `python spust_experiment_I.py` in a disposable copy). No new C result was supplied; the script is retained but its output is not reconstructed. The older Orange workflow is optional and its results must not be conflated with the final Python results.

## Data availability and limitations

The public update contains source code, aggregated results and selected charts, not original measurements, derived segment tables, segment-level predictions or serialized models. Access to the original data depends on the data owner's permission. Without the private inputs, full retraining cannot be reproduced from this package alone. Historical files already tracked by Git require a separate review; ignore rules do not remove them or their history.

## Author

Bc. David Lískovský — University of Ostrava, Faculty of Science, Department of Informatics and Computers.
