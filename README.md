# LIME Predictions

Research project exploring **model explainability** using **[LIME](https://github.com/marcotcr/lime)** (Local Interpretable Model-agnostic Explanations) with **XGBoost** classification.

**Authors:** Aamir Abatiyow & Payton Mosbey  
**University of Central Missouri** | December 2025

---

## Project Overview

This repository contains two applications of LIME for model explainability:

1. **Iris Classification** — Foundational research on the classic Iris dataset, exploring how LIME explains XGBoost and Logistic Regression predictions.

2. **NBA Performance Predictions** — Application of LIME to predict and explain NBA player performance classification using LeBron James' 2024–25 regular season data.

---

## NBA Performance Predictions

The primary application uses LIME analysis with XGBoost to predict NBA player performance based on rolling statistics. Performance is classified into four tiers:

| Tier | Points |
|------|--------|
| **Elite** | 30+ points |
| **High** | 20–29 points |
| **Medium** | 10–19 points |
| **Low** | <10 points |

### Data Pipeline

The pipeline fetches player game logs from the NBA API and constructs features including:

- **Rolling averages (last 5 games):** points, field goal attempts, field goal %, 3-point makes, 3-point %, free throw %, minutes
- **Game context:** home/away, days rest, back-to-back flag, game number in season
- **Opponent context:** opponent team

### Key Findings

Through iterative LIME analysis on incorrect predictions, accuracy was improved by identifying and removing misleading features:

| Trial | Features Removed | Test Accuracy | Prediction |
|-------|-----------------|---------------|------------|
| 1 | None (baseline) | 46% | Incorrect (Elite vs Medium) |
| 2 | `last_game_points` | 54% | Incorrect (Elite vs Medium) |
| 3 | `last_game_points`, `last_game_field_goal_attempts` | 69% | Correct (Medium) |

This demonstrates how LIME can guide feature engineering by revealing which features hurt prediction accuracy.

### Usage

```bash
# Fetch fresh data from NBA API (optional)
python nba/nba_json_build.py

# Train model and generate LIME explanations
python nba/nba_model.py
```

---

## Iris Classification (Research Foundation)

The Iris analysis trains classifiers on small dataset splits, evaluates held-out samples, and uses LIME to visualize which features pushed incorrect predictions toward the wrong class.

### Method

For each dataset in a processed JSON file:

| Step | Detail |
|------|--------|
| Features | `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm` |
| Label | `Species` → encoded with `LabelEncoder` |
| Train/Test | Train on all rows except the last; test on the last row |
| Models | `XGBClassifier` or `LogisticRegression` |
| Explain | On misclassifications, fit `LimeTabularExplainer` and save a contribution bar chart |

### Usage

```bash
# Run XGBoost + LIME analysis
python src/xgb_lime_analysis.py

# Run Logistic Regression baseline
python src/lr_lime_analysis.py

# Rebuild dataset splits (optional)
python src/build_datasets.py --num-datasets 15 --samples-per-species 10
```

---

## Repository Layout

```text
lime-predictions/
├── README.md
├── requirements.txt
├── nba/                           # NBA Performance Predictions
│   ├── nba_json_build.py          # Data pipeline (fetches from NBA API)
│   ├── nba_model.py               # XGBoost + LIME training/explanation
│   └── data/
│       ├── lebron_games.json      # Training data (LeBron 2024-25 season)
│       └── lebron_model.json      # Trained XGBoost model
├── src/                           # Iris Classification (research foundation)
│   ├── build_datasets.py          # CSV → JSON split builder
│   ├── xgb_lime_analysis.py       # XGBoost + LIME
│   └── lr_lime_analysis.py        # Logistic Regression + LIME
├── data/
│   ├── raw/iris.csv               # Original Iris table
│   └── processed/                 # Balanced splits (5, 10, 15 datasets)
└── outputs/
    ├── xgb/lime_plots/            # XGBoost LIME plots
    └── lr/lime_plots/             # Logistic Regression LIME plots
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run all commands from the **repository root**.

---

## Dependencies

| Package | Role |
|---------|------|
| `xgboost` | Gradient-boosted classifier |
| `scikit-learn` | Label encoding, train/test split, Logistic Regression |
| `lime` | Local model explanations |
| `pandas` / `numpy` | Data loading and numerics |
| `matplotlib` | LIME plot rendering |
| `nba-api` | NBA statistics API (for NBA project) |

---

## Conclusion

This research demonstrates that LIME can effectively guide feature engineering by revealing which features hurt prediction accuracy. By iteratively removing features that LIME identifies as pushing predictions in the wrong direction, model accuracy can be significantly improved.

Key takeaways:
- Use LIME primarily on **incorrect** predictions to identify problematic features
- Not all features that appear unhelpful should be removed — always verify with accuracy testing
- The pursuit of perfection is impossible; the goal should be **improvement**

---

## References

- GeeksforGeeks. "Linear Regression in Machine Learning." Sept 2018.
- GeeksforGeeks. "XGBClassifier." June 2025.
