import os
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold
)
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier
)
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

os.makedirs("graphs", exist_ok=True)
os.makedirs("results", exist_ok=True)

# 1. Load dataset
dataset = load_breast_cancer()
X = pd.DataFrame(dataset.data, columns=dataset.feature_names)

# 1 = Malignant, 0 = Benign
y = (dataset.target == 0).astype(int)

print("=" * 65)
print("ENSEMBLE METHODS COMPARISON")
print("=" * 65)
print("Total samples:", len(X))
print("Total features:", X.shape[1])

# 2. Same train-test split for all models
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Baseline models and tuning parameters
models = {
    "Random Forest": RandomForestClassifier(
        random_state=42, n_jobs=1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        random_state=42, n_jobs=1, eval_metric="logloss"
    )
}

param_grids = {
    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 5]
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200],
        "max_depth": [2, 3],
        "learning_rate": [0.05, 0.1]
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1]
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []
importances = pd.DataFrame({"Feature": X.columns})

# 4. Train, tune and evaluate
for name, model in models.items():
    print("\n" + "=" * 65)
    print("MODEL:", name)
    print("=" * 65)

    # Baseline training
    start = time.perf_counter()
    model.fit(X_train, y_train)
    baseline_time = time.perf_counter() - start

    baseline_pred = model.predict(X_test)
    baseline_acc = accuracy_score(y_test, baseline_pred)
    baseline_f1 = f1_score(y_test, baseline_pred)

    # Tune using training data only
    search = GridSearchCV(
        model,
        param_grids[name],
        scoring="f1",
        cv=cv,
        n_jobs=1
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # Time the tuned model's training separately
    start = time.perf_counter()
    best_model.fit(X_train, y_train)
    tuned_time = time.perf_counter() - start

    pred = best_model.predict(X_test)
    train_pred = best_model.predict(X_train)

    accuracy = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    train_f1 = f1_score(y_train, train_pred)

    print("Best parameters:", search.best_params_)
    print("Baseline accuracy:", round(baseline_acc, 4))
    print("Baseline F1:", round(baseline_f1, 4))
    print("Tuned accuracy:", round(accuracy, 4))
    print("Tuned F1:", round(f1, 4))
    print("Training F1:", round(train_f1, 4))
    print("CV best F1:", round(search.best_score_, 4))
    print("Baseline training time:", round(baseline_time, 4))
    print("Tuned training time:", round(tuned_time, 4))

    results.append({
        "Model": name,
        "Baseline Accuracy": baseline_acc,
        "Baseline F1": baseline_f1,
        "Tuned Accuracy": accuracy,
        "Tuned F1": f1,
        "Train F1": train_f1,
        "CV F1": search.best_score_,
        "Baseline Time (s)": baseline_time,
        "Tuned Time (s)": tuned_time,
        "Best Parameters": str(search.best_params_)
    })

    importances[name] = best_model.feature_importances_

# 5. Save comparison results
results_df = pd.DataFrame(results)
results_df.to_csv("results/model_comparison.csv", index=False)
importances.to_csv("results/feature_importance.csv", index=False)

print("\nFINAL MODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# 6. Plot accuracy and F1
results_df.set_index("Model")[
    ["Baseline Accuracy", "Tuned Accuracy", "Tuned F1"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Ensemble Model Performance")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("graphs/model_performance.png", dpi=300)
plt.close()

# 7. Compare top 10 features
top_features = (
    importances.set_index("Feature")
    .mean(axis=1)
    .nlargest(10)
    .index
)

importances.set_index("Feature").loc[top_features].plot(
    kind="barh", figsize=(12, 8)
)

plt.title("Top 10 Feature Importances")
plt.xlabel("Feature Importance")
plt.tight_layout()
plt.savefig("graphs/feature_importance.png", dpi=300)
plt.close()

# 8. Print top features for each model
print("\nTOP 5 FEATURES BY MODEL")

for name in models:
    print("\n", name)
    print(
        importances.set_index("Feature")[name]
        .nlargest(5).to_string()
    )

# 9. Final result
winner = results_df.loc[results_df["Tuned F1"].idxmax()]

print("\nHighest test F1 model:", winner["Model"])
print("Test F1:", round(winner["Tuned F1"], 4))
print("\nGraphs and CSV results saved successfully.")
print("=" * 65)