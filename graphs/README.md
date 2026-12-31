# Ensemble Methods – Machine Learning Comparison

## 1. Project Overview

This project compares three ensemble learning algorithms on the Breast Cancer Wisconsin dataset:

- Random Forest
- Gradient Boosting
- XGBoost

The objective is to compare baseline and tuned models based on accuracy, F1-score, training time and feature importance.

## 2. Dataset Information

| Property | Value |
|---|---:|
| Dataset | Breast Cancer Wisconsin |
| Total samples | 569 |
| Features | 30 |
| Training samples | 455 |
| Testing samples | 114 |
| Test size | 20% |
| Random state | 42 |

**Target variable:**
- 0 – Benign
- 1 – Malignant

## 3. Ensemble Learning Methods

### Random Forest
Random Forest combines multiple decision trees using bagging to reduce variance and improve prediction stability.

### Gradient Boosting
Gradient Boosting builds decision trees sequentially, with each new tree correcting errors made by previous trees.

### XGBoost
XGBoost is an optimized gradient boosting algorithm that uses regularization and efficient tree-building techniques.

## 4. Project Methodology

1. Load the dataset using Scikit-learn.
2. Split the dataset into training and testing sets.
3. Train all three baseline models.
4. Tune hyperparameters using stratified 5-fold cross-validation.
5. Evaluate the tuned models on the same test set.
6. Compare feature importance and training time.
7. Recommend a model based on the results.

Hyperparameter tuning was performed using training data only.

## 5. Hyperparameter Tuning

| Model | Best Parameters |
|---|---|
| Random Forest | n_estimators=100, max_depth=5 |
| Gradient Boosting | n_estimators=200, max_depth=2, learning_rate=0.1 |
| XGBoost | n_estimators=200, max_depth=5, learning_rate=0.1 |

## 6. Model Performance Comparison

| Metric | Random Forest | Gradient Boosting | XGBoost |
|---|---:|---:|---:|
| Baseline Accuracy | 97.37% | 96.49% | 96.49% |
| Baseline F1 | 96.30% | 95.00% | 95.00% |
| Tuned Accuracy | 97.37% | 96.49% | 97.37% |
| Tuned F1 | 96.30% | 95.00% | 96.30% |
| Training F1 | 99.11% | 100% | 100% |
| Best CV F1 | 95.53% | 96.74% | 96.15% |

Random Forest and XGBoost achieved the highest test accuracy and F1-score. Gradient Boosting achieved the highest cross-validation F1-score.

### Performance Graph

![Model Performance](graphs/model_performance.png)

## 7. Training Time Comparison

| Model | Baseline Time | Tuned Time |
|---|---:|---:|
| Random Forest | 0.1391 s | 0.0885 s |
| Gradient Boosting | 0.2011 s | 0.2876 s |
| XGBoost | 0.0947 s | 0.1893 s |

Random Forest was the fastest tuned model in this run. Training times may vary depending on hardware and system load. These times exclude hyperparameter search.

## 8. Feature Importance Analysis

### Top Five Features

| Rank | Random Forest | Gradient Boosting | XGBoost |
|---|---|---|---|
| 1 | Worst area | Worst radius | Worst perimeter |
| 2 | Worst concave points | Worst perimeter | Worst radius |
| 3 | Worst radius | Mean concave points | Mean concave points |
| 4 | Worst perimeter | Worst concave points | Worst concave points |
| 5 | Mean concave points | Mean texture | Worst concavity |

### Feature Importance Graph

![Feature Importance](graphs/feature_importance.png)

All three models identified worst radius, worst perimeter and worst concave points among their top five features.

However, the models assigned different importance values and rankings. Their built-in importance measures also differ, so the values should not be treated as directly equivalent.

## 9. Bagging vs Boosting

| Property | Random Forest | Gradient Boosting | XGBoost |
|---|---|---|---|
| Technique | Bagging | Boosting | Boosting |
| Tree construction | Independent trees | Sequential trees | Sequential trees |
| Main benefit | Variance reduction | Error correction | Regularized error correction |
| Overfitting control | Tree averaging | Depth and learning rate | Regularization and tuning |

## 10. Final Recommendation

Random Forest is recommended for this dataset based on the observed test performance and tuned training time.

### Reasons

- Achieved 97.37% test accuracy.
- Achieved 96.30% test F1-score.
- Tied with XGBoost on test performance.
- Had the shortest tuned training time in this run.
- Had a smaller training-to-test F1 gap than the boosting models.

Gradient Boosting achieved the highest cross-validation F1-score, making it a strong alternative.

Random Forest's averaging of independently trained trees may help reduce variance. The larger training-to-test gaps of the boosting models suggest possible overfitting, although more validation would be needed to confirm this.

## 11. Project Structure

```text
ML-Ensemble-Methods/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── graphs/
│   ├── model_performance.png
│   └── feature_importance.png
└── results/
    ├── model_comparison.csv
    └── feature_importance.csv
```

## 12. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- XGBoost

## 13. How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the program:

```bash
python main.py
```

The program automatically generates comparison graphs and CSV files.

## 14. Conclusion

This project demonstrated the performance differences between bagging and boosting approaches.

Random Forest and XGBoost achieved the best test F1-score, while Gradient Boosting performed best during cross-validation.

Random Forest was selected as the preferred model for this experiment because of its strong test performance and lower tuned training time.
