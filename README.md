# SCC Rheological Properties Predictor

Predicts the two Bingham parameters of self compacting concrete, yield stress and plastic viscosity  from three standard fresh state tests and No rheometer required.

Supporting software for a manuscript submitted to *Automation in Construction* (2026).

# What it does

You measure slump flow and  V-funnel flow time and L-box passing ratio  which most producers already do for acceptance. The application returns an estimate of yield stress in Pa and plastic viscosity in Pa·s  and checks whether that combination falls inside the SCC acceptance area of Wallevik (2011).

# Live application

https://scc-rheological-properties-predictor.streamlit.app/

The hosted application sleeps after 12 hours without traffic. If you land on a sleeping page, click to wake it, or run it locally with the commands below.

# Run it locally

```bash
git clone https://github.com/hedidi-hanane/SCC-Rheological-Properties-Predictor
cd SCC-Rheological-Properties-Predictor
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Python 3.10 to 3.12. CatBoost does not always ship a wheel for the newest Python release, so a very recent interpreter may fail to install the dependencies.

# Validity ranges

The models were trained on the ranges below. **Outside them the predictions are not reliable.**

| Input | Training range |
|---|---|
| Slump flow | 52 to 88 cm |
| V-funnel flow time | 3 to 60 s |
| L-box passing ratio | 0.29 to 1.01 |

Gradient boosted trees do not extrapolate. Beyond the training range the prediction stops responding to the input and stays constant at the value of the nearest leaf, with no warning. A slump flow of 95 cm returns the same number as 88 cm. The application flags this, but if you load the models into your own code you must check the inputs yourself.

# Accuracy

Held-out test set, GA-optimised CatBoost, 298 mixtures.

| Target | R² train | R² test | RMSE | MAE | CV mean | CV std |
|---|---|---|---|---|---|---|
| Yield stress (Pa) | 0.9986 | 0.9651 | 3.741 | 2.568 | 0.9663 | 0.0186 |
| Plastic viscosity (Pa·s) | 0.9741 | 0.9117 | 19.241 | 12.740 | 0.8921 | 0.0454 |

Cross-validation is ten-fold on the training portion. Hyperparameters were selected by a genetic algorithm using the cross-validated R² as fitness, on the training portion only.

Seven learner families were compared under the same protocol. CatBoost was retained for deployment because it is the only one ranked among the top three on both targets and on both metrics and because tree ensembles need no fitted scaler at inference, which removes an entire class of production failure.

# Acceptance criterion

A predicted pair (μ, τ₀) is accepted when it falls inside the SCC area of Wallevik (2011) or touches its boundary within a tolerance of 2 units. Vertices in (Pa·s, Pa):

```
(15, 35)  (15, 64)  (70, 20)  (117, 0)  (49, 0)
```


# Repository contents

app.py                    Streamlit application
export_models.py          Rebuilds the two .cbm files from the source data
yield_stress_model.cbm    GA-optimised CatBoost model, yield stress
viscosity_model.cbm       GA-optimised CatBoost model, plastic viscosity
model_metadata.json       Training ranges and performance figures
requirements.txt          Pinned dependencies
assets/                   Interface images
training/                 Training scripts for all models
SCC RHEOLOGICAL PROPERTIES CALCULATOR.xlsx| Offline Excel calculator implementing the symbolic regression equations 

Models are stored in the native CatBoost binary format rather than through Python object serialisation so they load across library versions and carry no executable payload
# Online Calculator

An online spreadsheet calculator implementing the proposed symbolic regression equations is available here:

[SCC RHEOLOGICAL PROPERTIES CALCULATOR](https://docs.google.com/spreadsheets/d/1V9aeyiKEZWCM3JTMjPd1Re_gn4MUDOLCu1PX0YlPR1Y/edit?usp=sharing)

The online calculator allows users to enter the standard fresh-state test results and obtain estimates of yield stress and plastic viscosity directly in a web browser.

# Offline Calculator

The Microsoft Excel calculator can be downloaded from this repository:

[SCC Rheological Properties Calculator – Excel](./SCC%20RHEOLOGICAL%20PROPERTIES%20CALCULATOR.xlsx)

The offline calculator implements the proposed symbolic regression equations and can be used without an Internet connection.
# Limitations

The models estimate rheological parameters from workability indices. They do not measure them and cannot replace rheometry where a contractual value is required.

They were trained on mixtures compiled from published experimental campaigns, so their applicability is bounded by the compositions represented in that database. 


# Citation
Hedidi, H.; Naadia, T. SCC Rheological Properties Predictor (v1.2). Zenodo, 2026.
DOI: [https://doi.org/10.5281/zenodo.21850186]
# License

MIT. See LICENSE.

