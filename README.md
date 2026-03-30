# 🏠 House Price Prediction — Kaggle Competition

**Public Leaderboard Score: 0.12724 RMSE**  
End-to-end machine learning pipeline for predicting residential property sale prices using the [Ames Housing Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

---

## 📋 Project Overview

This project tackles the classic Kaggle House Prices competition as a full data science workflow — from raw data exploration through to a submitted leaderboard prediction. The goal was to build a clean, well-documented pipeline that demonstrates real-world ML skills rather than just maximising score.

**Key result:** Gradient Boosting achieved a cross-validation RMSE of 0.1237 (log scale), consistent with the public leaderboard score of 0.12724 — indicating the model generalises well to unseen data.

---

## 🗂️ Repository Structure

```
house-prices/
│
├── notebook.ipynb        # Full analysis notebook (EDA → modelling → submission)
├── submission.csv        # Final predictions submitted to Kaggle
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🔍 Methodology

### 1. Exploratory Data Analysis
- Examined distributions of 79 features across 1,460 training samples
- Identified that the target variable (`SalePrice`) is right-skewed — applied log transformation to normalise
- Found that missing values are largely **meaningful absences** (e.g. `PoolQC` missing = no pool) rather than data collection errors

### 2. Missing Value Treatment
| Strategy | Columns |
|---|---|
| Fill with `'None'` | PoolQC, Alley, Fence, FireplaceQu, Garage/Basement quality columns |
| Fill with `0` | Numeric garage/basement area columns |
| Neighbourhood median imputation | LotFrontage |
| Mode imputation | Electrical (1 missing value) |

### 3. Feature Engineering
Five new features were created, all showing stronger correlation with SalePrice than the original columns:

| Feature | Description | Correlation with SalePrice |
|---|---|---|
| `QualxSF` | OverallQual × GrLivArea interaction | **0.80** |
| `TotalSF` | Sum of all floor area (basement + 1st + 2nd floor) | 0.78 |
| `TotalBaths` | Weighted bathroom count (full = 1, half = 0.5) | 0.67 |
| `HouseAge` | Years between build year and sale year | -0.59 |
| `RemodAge` | Years between remodel year and sale year | -0.57 |

> **Notable finding:** `QualxSF` (the interaction between quality rating and living area) outperformed either feature individually, capturing the combined effect that a larger *and* higher-quality home commands a disproportionately higher price.

### 4. Model Comparison (5-fold Cross-Validation)

| Model | CV RMSE | Std Dev |
|---|---|---|
| **Gradient Boosting** | **0.1237** | 0.0098 |
| XGBoost | 0.1244 | 0.0106 |
| Random Forest | 0.1377 | 0.0084 |
| Ridge Regression | 0.1468 | 0.0230 |

Gradient Boosting was selected as the final model based on lowest CV RMSE.

### 5. Data Leakage Detection
During development, a `log_price` column was identified in the feature set with a perfect 1.0 correlation with the target — causing artificially low RMSE scores (~0.005). Removing this column restored realistic scores. This is documented in the notebook as a real-world debugging example.

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
```

Install with:
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

1. Clone this repository
```bash
git clone https://github.com/YOUR_USERNAME/house-prices.git
cd house-prices
```

2. Download the competition data from [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) and place `train.csv` and `test.csv` in the root folder

3. Run the notebook
```bash
jupyter notebook notebook.ipynb
```

---

## 📈 Results

- **Leaderboard RMSE: 0.12724** (top ~25% of all submissions)
- CV RMSE of 0.1237 closely matches leaderboard score — no overfitting
- Gradient Boosting outperformed XGBoost, Random Forest, and Ridge

---

## 🛠️ Tech Stack

`Python` `pandas` `NumPy` `scikit-learn` `XGBoost` `Matplotlib` `Seaborn` `Jupyter`

---

## 👤 Author

**Amirreza Amini**  
MSc Data Science — Middlesex University (Best Project Award)  
[LinkedIn](https://linkedin.com/in/YOUR_PROFILE) · [Kaggle](https://www.kaggle.com/YOUR_USERNAME)
Kaggle House price predictioin
