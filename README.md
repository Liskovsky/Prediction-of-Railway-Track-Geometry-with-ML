# Prediction of Railway Track Geometry with Machine Learning

Machine-learning workflow for **diagnostic prediction of later railway track geometry condition** using a combination of geodetic measurements and technological data recorded during tamping operations.

The repository accompanies a master's thesis at the **University of Ostrava, Faculty of Science, Department of Informatics and Computers**. The main goal is to investigate whether information already available during railway construction can be used to identify track segments with an increased risk of later geometric instability.

> **Research prototype.**  
> The models and outputs in this repository are intended for research and engineering analysis. They are not a replacement for mandatory railway inspection, geodetic verification, or safety-critical decision-making.

---

## Project idea

Conventional evaluation of a newly constructed railway track focuses mainly on the final measured geometry. This project extends that view by combining:

- repeated **geodetic measurements** of track geometry,
- **tamping-machine technological records**,
- physically interpretable engineered features,
- anomaly detection,
- supervised machine-learning models,
- and cross-track validation.

The investigated process can be summarized as:

```text
G1 → D1 → G2 → D2 → G3 → consolidation / trial operation → G4
```

where:

- `G1–G3` are geodetic measurement cycles available before prediction,
- `D1–D2` are tamping-machine interventions,
- `G4` is the later control measurement used to define the target state and to evaluate predictions.

The predictive task is therefore:

```text
X = f(G1, D1, G2, D2, G3)
            ↓
     ML classifier
            ↓
 predicted later condition
            ↓
      compared with G4
```

---

## Main research question

Can the later geometric condition of a railway track be estimated from geodetic and tamping-machine data that are already available during construction?

The project does **not** attempt to identify a single universally valid model. A key part of the work is to test how well relationships learned on one track transfer to another track with a different data profile.

---

## Data and target definition

The experimental dataset originates from the construction of **Mstětice railway station** and contains four analysed tracks (`K1–K4`).

The target variable `Y_OK` is derived exclusively from the later control measurement `G4`:

```text
Y_OK = 1  if |Z_G4| ≤ 5 mm and |S_G4| ≤ 10 mm
       0  otherwise
```

where:

- `Z_G4` is the vertical geometry deviation,
- `S_G4` is the lateral alignment deviation.

In the evaluation, class `0` represents the **risk / non-compliant class**.

### Important anti-leakage rule

All predictor variables are constructed only from information available no later than `G3` and interventions `D1–D2`.

`G4` is **not used as an input feature**. It is used only:

1. to derive the target label for supervised training on the training track,
2. and to evaluate predictions on the test track.

The spatial variable `Pos_m` is used only for synchronization and as a meta attribute. It is **not a model predictor**, because including it allowed models to learn the physical location of problematic sections instead of more general relationships between geometry and technology.

---

## Workflow

The implementation is modular and combines **Python**, **Jupyter Notebook**, and **Orange Data Mining**.

The main processing pipeline consists of:

1. parsing GEO and DRP input data,
2. conversion to a common longitudinal coordinate,
3. interpolation to a **0.25 m spatial grid**,
4. determination of the common spatial overlap,
5. safe merging and data-consistency checks,
6. construction of physically interpretable features,
7. evaluation of Dynamic Track Stabilisation (`DGS`),
8. creation of the `Y_OK` target from `G4`,
9. anomaly detection using **Isolation Forest**,
10. preparation of the final model domain,
11. training **Random Forest** and **Gradient Boosting** models,
12. interpretation using feature relevance, decision trees, SHAP and PDP,
13. cross-track validation against the later `G4` state.

---

## Feature engineering

The final modelling configuration uses **45 numerical predictors**.

Main feature groups include:

### Technological and operational features

- `DGS_status_D1`, `DGS_status_D2`
- `DGS_need_D1`, `DGS_need_D2`
- `DGS_known_D1`, `DGS_known_D2`
- `DGS_used_D1`, `DGS_used_D2`
- `DGS-Frequency_D1`, `DGS-Frequency_D2`
- `SqueezeTime_D1`, `SqueezeTime_D2`
- `TampingDepth_D1`, `TampingDepth_D2`
- `Qvw_D1`, `Qvw_D2`
- vertical-load parameters

### Geometry, correction and residual features

- `Rz_D1`, `Rz_D2`
- `Rs_D1`, `Rs_D2`
- `PerRz`, `PerRs`
- `AuditZved_D1`, `AuditZved_D2`
- `Cant_D1`, `Cant_D2`
- `Gauge_D1`, `Gauge_D2`
- `Twist_D1`, `Twist_D2`
- `RTwist`
- `FrontOffset_D1`, `FrontOffset_D2`
- `ZAsymetrie_D1`

### Drift and supplementary features

- `DriftZ_D1`, `DriftZ_D2`
- `DriftS_D1`, `DriftS_D2`
- `Speed_D1`, `Speed_D2`
- `IF_score`

Meta attributes such as `Pos_m` are retained for spatial alignment and visualization but are excluded from the classifier input matrix.

---

## Dynamic Track Stabilisation (DGS)

The DGS logic evaluates three separate questions for each intervention:

- **Was stabilisation required?**
- **Is information about stabilisation available?**
- **Was stabilisation actually used?**

For the current implementation, the need for DGS is derived from the applied lift using a threshold of:

```text
60 mm
```

The resulting categorical DGS status distinguishes standard, preventive, required-and-used, required-but-not-used, and unknown states.

This allows the ML models to use the technological context of the intervention rather than a single raw stabilisation value.

---

## Models

Two supervised ensemble classifiers are evaluated:

- **Random Forest**
- **Gradient Boosting**

An additional **Isolation Forest** model is used to describe statistical atypicality of individual segments. Its continuous output `IF_score` is used as one of the predictor features.

Isolation Forest is not interpreted as direct evidence of mechanical instability; it is only an indicator of how unusual a segment is relative to the analysed data profile.

---

## Validation strategy

The main validation is **cross-track validation**.

A classifier is trained on one track and then applied **without retraining** to each of the remaining tracks.

With four tracks (`K1–K4`), this creates:

```text
12 cross-track scenarios per algorithm
```

Examples:

```text
K1 → K2
K1 → K3
K1 → K4

K2 → K1
...
K4 → K3
```

This approach is intentionally stricter than a random split of neighbouring spatial samples. It tests whether the learned relationships generalize to a different track profile rather than only to nearby interpolated observations.

---

## Evaluation metrics

Because the target classes are not equally represented across tracks, no single metric is treated as sufficient.

The evaluation combines:

- Accuracy
- Precision
- Recall / Sensitivity
- Specificity
- F1-score
- ROC AUC
- Matthews Correlation Coefficient (`MCC`)
- direct agreement with the control state `G4`

A high F1-score alone can be misleading when a classifier strongly prefers one class. For this reason, F1 is always interpreted together with specificity, AUC, MCC and the confusion matrix.

---

## Current experimental results

Across all 12 cross-track scenarios, the average results are:

| Model | F1 | AUC | MCC | Agreement with G4 |
|---|---:|---:|---:|---:|
| Random Forest | 0.526 | 0.534 | 0.010 | 47.208% |
| Gradient Boosting | 0.542 | 0.526 | 0.050 | 49.283% |

The difference between Random Forest and Gradient Boosting is relatively small compared with the differences between individual train/test track combinations.

The main finding is therefore **not that one algorithm is universally superior**. Instead:

- transferability depends strongly on the training and test data profiles,
- some scenarios achieve high F1 while still having poor specificity or MCC,
- model scores may contain useful discriminatory information even when the default binary decision threshold performs poorly,
- geodetic and technological features together contain information relevant to later track condition,
- broader validation on additional construction sites is required before practical deployment.

---

## Model interpretation

The project combines several complementary interpretation methods:

- **Information Gain**
- **Gini importance**
- **ReliefF**
- representative Random Forest trees
- Gradient Boosting decision structures
- **SHAP**
- **Partial Dependence Plots (PDP)**

Feature importance is interpreted as evidence of statistical/model relevance within the available dataset — **not as proof of causality**.

Across individual tracks, important features frequently include residual, drift, audit and geometric characteristics, but their ranking varies substantially between tracks.

---

## Main source files

The software implementation is divided into scripts and notebooks corresponding to individual pipeline stages.

| File | Purpose |
|---|---|
| `drp geo parser.ipynb` | DRP parsing, GEO loading, spatial normalization, interpolation and preparation of common data branches |
| `Spojeni dat.py` | Safe merge using `Pos_m`, duplicate detection and consistency checks |
| `Residuum zdvihu.py` | Lift residual and audit feature calculation |
| `Residuum posunu.py` | Alignment residual calculation |
| `Drift posun zdvih.py` | Geometry drift features |
| `Asymetrie zdvihu.py` | Lift asymmetry feature |
| `Zborceni koleje.py` | Track twist-related features |
| `DGS zasah 1.py` | DGS evaluation for intervention D1 |
| `DGS zasah 2.py` | DGS evaluation for intervention D2 |
| `Definice Y OK.py` | Construction of the target variable from G4 |
| `Isolation Forest.py` | Anomaly detection and `IF_score` generation |
| `Vizualizace RF modelu.py` | Random Forest interpretation and visualization |
| `Vizualizace GB modelu.py` | Gradient Boosting interpretation, SHAP and PDP |
| `Porovnani predikce - realita.py` | Comparison of predictions with the G4 control state |

Some transformations are also implemented as **Python Script nodes directly inside Orange Data Mining workflows**.

---

## Software stack

The project uses:

- Python
- pandas
- NumPy
- scikit-learn
- Jupyter Notebook
- Orange Data Mining
- SHAP
- Matplotlib / supporting visualization tools

Exact package versions should be recorded in a dedicated environment or requirements file for full reproducibility.

---

## Reproducibility notes

When reproducing the experiments, the following methodological constraints are essential:

1. Do not use raw `G4` values as model inputs.
2. Keep `Pos_m` as a synchronization/meta attribute only.
3. Preserve the chronological structure `G1 → D1 → G2 → D2 → G3 → G4`.
4. Apply the same feature construction to training and test tracks.
5. Fit predictive models only on the selected training track.
6. Apply the trained model to the test track without further classifier training.
7. Evaluate the result against the test track's `G4` state only after prediction.
8. Interpret F1 together with AUC, MCC, recall and specificity.

These rules are important for avoiding data leakage and unrealistically optimistic validation results.

---

## Research context

This repository focuses on **newly constructed railway tracks**, where long historical time series are usually not available.

Instead of relying primarily on years of operational measurements, the approach investigates whether the technological history of construction itself contains early diagnostic information about later geometry stability.

The intended practical use is a **decision-support layer** that could highlight sections deserving increased technical attention before handover or during warranty monitoring.

It is not intended to autonomously prescribe maintenance actions.

---

## Limitations

The current study is based on four tracks from a single construction project.

Consequently:

- the dataset is heterogeneous but geographically limited,
- cross-track transfer is not consistently strong,
- decision thresholds are not universally calibrated,
- model importance does not imply physical causality,
- results should not be generalized to other construction sites without additional validation.

Future work should validate the methodology on independent railway construction projects and investigate more robust domain-transfer and calibration strategies.

---

## Author

**Bc. David Lískovský**  
Master's thesis project  
University of Ostrava — Faculty of Science  
Department of Informatics and Computers

Repository:  
https://github.com/Liskovsky/Prediction-of-Railway-Track-Geometry-with-ML

---

## Citation

If you use this repository in academic work, please cite the associated master's thesis.

A formal BibTeX citation can be added here once the thesis is officially published.

---

## Disclaimer

This repository contains an experimental research workflow. Railway infrastructure is safety-critical. Any practical use of the presented methods must be independently validated and must comply with applicable railway standards, engineering procedures and inspection requirements.
