# Boston Housing Price Prediction
Decision tree regression project for estimating inflation-adjusted home values, built to emphasize **model evaluation**, **learning curves**, and **bias–variance tradeoffs** (not single-metric chasing).

---

## TL;DR

**What:** Predict `MEDV` (inflation-adjusted home value) from `RM`, `LSTAT`, `PTRATIO`  
**Model:** Decision Tree Regressor + GridSearchCV (R² scoring)  
**Key result:** Best depth selected by CV: **`max_depth = 4`**  
**Outputs:** Price stats + learning/complexity diagnostics + 3 example client predictions  
**Tech stack:** Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter

---

## Project Motivation

This project was completed as part of a **University of Chicago coursework assignment** focused on **supervised learning** and **model evaluation**. The goal is to demonstrate how to make model choices with evidence using **diagnostic plots** and **cross-validation** to reason about **underfitting vs overfitting** and to select model complexity responsibly.

Decision trees are a good fit for this assignment because they are interpretable and can overfit quickly, making bias–variance behavior easy to observe and explain.

---

## Clinical / Business Problem 

The goal is to estimate inflation-adjusted home values using a limited set of housing and neighborhood features. Given these constraints, the analysis is structured around three questions that guide model selection and evaluation:

- **Where does the model begin to overfit as complexity increases?**
- **Which tree depth generalizes best under cross-validation?**
- **Do model predictions remain stable across different train/test splits?**

Answering these questions determines whether the resulting model is suitable for downstream analytical or decision-making use cases.


---

## Dataset

- File: `housing.csv`
- Shape: **489 rows × 4 columns**
- Target: `MEDV` (inflation-adjusted median home value)
- Features:
  - `RM` — average number of rooms
  - `LSTAT` — % lower-status population
  - `PTRATIO` — pupil–teacher ratio

> Note: This dataset is a widely used educational benchmark and has known social/ethical limitations. It’s used here strictly for methodological learning.

---

## Quickstart

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
jupyter notebook boston_housing.ipynb
```

---
## Model Approach

### Evaluation Metric
- **Metric:** R² (`sklearn.metrics.r2_score`)
- The notebook includes a **sanity-check toy example** to validate the metric implementation  
  - Example output: **R² = 0.923**

---

### Train / Test Split
- **Test size:** 20%
- **Random state:** 100

This split is used consistently throughout the notebook for baseline evaluation.

---


### Diagnostics

Model behavior is evaluated using diagnostic plots generated via `visuals.py`. These plots provide direct evidence for underfitting, overfitting, and generalization behavior.

#### Learning Curves

<img width="742" height="553" alt="Screenshot 2026-01-11 at 8 51 51 PM" src="https://github.com/user-attachments/assets/252266d7-76b9-4be0-a787-56132b9f7e39" />


Learning curves compare training and validation performance as the number of training samples increases for different tree depths.

Key observations:
- Shallow trees (e.g. `max_depth = 1`) underfit and plateau early.
- Moderate depth (`max_depth = 3`) shows convergence between training and validation scores.
- Deeper trees achieve higher training scores but do not meaningfully improve validation performance.
- Validation curves plateau early, indicating that adding more data would not significantly improve performance for deeper trees.

#### Model Complexity Curves

<img width="478" height="357" alt="Screenshot 2026-01-11 at 8 52 04 PM" src="https://github.com/user-attachments/assets/2ddc90b1-34af-4987-9c84-a39f0b84d3e6" />


The complexity curve shows training and validation performance as a function of tree depth.

Key observations:
- Training performance increases monotonically with depth.
- Validation performance peaks at low-to-moderate depth (around 3–4).
- Beyond this point, increased depth leads to widening train–validation gaps, indicating overfitting.

These diagnostics motivate constraining model complexity prior to final model selection.


---

### Hyperparameter Tuning

- **Model:** `DecisionTreeRegressor()`
- **Search method:** `GridSearchCV`
- **Parameter grid:** `max_depth = 1..10`
- **Cross-validation:** `ShuffleSplit(test_size=0.20, random_state=0)`
- **Scoring:** R² (via `make_scorer`)

---

## Model Performance

### Best Model (from Grid Search)

- **Optimal hyperparameter:** `max_depth = 4`

This value is selected by cross-validation as the best-performing depth on held-out splits.  
Deeper trees do not consistently outperform this setting and exhibit poorer generalization.

---

### Example: Predicting Selling Prices

To illustrate how the model would be used in practice, here's a simple pricing scenario: Assume you are a **real estate agent in the Boston area** using the trained model to help clients estimate selling prices for their homes. For three clients, the following information is collected:

| Feature | Client 1 | Client 2 | Client 3 |
|------|---------:|---------:|---------:|
| Total number of rooms | 5 | 4 | 8 |
| Neighborhood poverty level (%) | 17% | 32% | 3% |
| Student–teacher ratio | 15-to-1 | 22-to-1 | 12-to-1 |

These feature vectors are passed into the tuned decision tree model (`max_depth = 4`) to generate price estimates.

**Predicted selling prices:**

- Client 1: **$401,333.33**
- Client 2: **$240,947.37**
- Client 3: **$893,700.00**

The ordering of predictions is consistent with feature intuition from earlier analysis: homes with more rooms, lower neighborhood poverty, and lower student–teacher ratios receive higher estimated values.


---

## Key Takeaways

- **Cross-validation selects a shallow tree (`max_depth = 4`)** as the best generalizing model for this dataset and feature set; deeper trees do not win reliably on held-out splits.

- **The diagnostic plots are the core evidence of the assignment.**  
  Learning curves and complexity curves directly show when the model transitions from capturing signal to fitting noise.

- **Predictions align with feature intuition from EDA.**  
  Higher room counts and lower `LSTAT` values correspond to higher predicted prices, consistent with observed relationships in the data.

---

## Limitations

- Limited feature set
- Single model family (decision trees only)
- Educational dataset; not intended for real-world valuation

---

## Next Steps

If there were more time, I'd have:
- Compared against Random Forest and Gradient Boosting using the same diagnostics
- Added MAE / RMSE for error interpretability
- Exported diagnostic plots and embed them in this README

---

## How To Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
jupyter notebook boston_housing.ipynb
```
