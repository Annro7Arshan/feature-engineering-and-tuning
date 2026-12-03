import pandas as pd
import seaborn as sns
import joblib
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __name__ == "__main__":
    
    print("=== LOADING DATA ===")
    df = sns.load_dataset("titanic")

    print("\n=== CREATING ENGINEERED FEATURES ===")
    df['FamilySize'] = df['sibsp'] + df['parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    print("Created Features: 'FamilySize' and 'IsAlone'")

    original_features = ['pclass', 'age', 'sibsp', 'parch', 'fare']
    new_features = original_features + ['FamilySize', 'IsAlone']

    X_original = df[original_features]
    X_new = df[new_features]
    y = df['survived']

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n=== BEFORE: Original Features (Logistic Regression) ===")
    before_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=42))
    ])
    before_scores = cross_val_score(before_pipeline, X_original, y, cv=cv_strategy, scoring='f1')
    print(f"Before Mean F1-Score: {before_scores.mean():.4f}")

    print("\n=== AFTER: Engineered Features + Tuning (Random Forest) ===")
    after_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', RandomForestClassifier(random_state=42))
    ])

    param_grid = {
        'model__n_estimators': [50, 100],
        'model__max_depth': [3, 5],
        'model__min_samples_split': [2, 5]
    }

    # Switch to multiprocessing backend to avoid Windows loky crash
    with joblib.parallel_backend('multiprocessing'):
        grid_search = GridSearchCV(
            after_pipeline, 
            param_grid, 
            cv=cv_strategy, 
            scoring='f1', 
            n_jobs=1  # Set to 1 to completely disable parallel processing
        )
        grid_search.fit(X_new, y)

    print(f"Best Hyperparameters Found: {grid_search.best_params_}")
    print(f"After (Best) Mean F1-Score: {grid_search.best_score_:.4f}")

    print("\n=== MEASURED IMPROVEMENT ===")
    improvement = grid_search.best_score_ - before_scores.mean()
    print(f"Improvement in F1-Score: {improvement:+.4f}")
