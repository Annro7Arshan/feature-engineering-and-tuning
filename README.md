# Titanic: Feature Engineering & Hyperparameter Tuning

This project demonstrates an advanced machine learning workflow to improve model performance on the Titanic dataset. It fulfills the Task 03 requirements by moving beyond basic models using feature engineering and hyperparameter search.

## 🛠️ Methodology
*   **Engineered Features (2):** 
    *   `FamilySize`: Combined `sibsp` and `parch` plus the passenger.
    *   `IsAlone`: A binary flag indicating if the passenger traveled alone.
*   **Cross-Validation:** Implemented `StratifiedKFold` (5 folds) instead of a single train/test split to ensure robust evaluation.
*   **Hyperparameter Tuning:** Used `GridSearchCV` to find the optimal parameters for a `RandomForestClassifier`.

## 📊 Results (Before vs. After)
*(Evaluated using F1-Score to properly account for class imbalance)*

*   **Before (Logistic Regression on original features):** `0.5298`
*   **After (Tuned Random Forest with new features):** `0.6145`
*   **Measured Improvement:** **`+0.0847`** 

## 🚀 How to Run
1. Ensure you have the required libraries:
   ```bash
   pip install pandas seaborn scikit-learn
