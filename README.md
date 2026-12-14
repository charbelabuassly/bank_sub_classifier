# Bank Marketing Subscription Classifier

This project predicts whether a bank customer subscribes to a term deposit (`y = yes`) using the UCI Bank Marketing `bank-full.csv` dataset. It compares linear and tree-based classifiers.

## Evaluation Flow

- The preprocessing notebook creates stratified train, validation, and test partitions (about 64%, 16%, and 20%).
- One-Hot Encoding and `StandardScaler` are fit on the training partition only. The fitted transformations are then applied to validation and test data.
- Logistic Regression and Linear SVM use scaled features. Decision Tree and Random Forest models use unscaled features.
- Hyperparameters and learning rates are selected using training and validation data. The held-out test set has not been evaluated and remains reserved for final model assessment.
- Models are compared using Accuracy, Precision, Recall, and F1-score. The positive class is `yes`.

## Validation Results

The chart shows validation Precision, Recall, F1-score, and Accuracy for each evaluated model configuration. The dashed line marks the approximate accuracy of predicting the majority class (`no`) for every customer, illustrating why accuracy alone is not sufficient for this imbalanced target.

![Validation precision, recall, F1-score, and accuracy for all model configurations](reports/figures/validation_model_metrics.png)

| Model | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression - default | 0.895 | 0.676 | 0.195 | 0.303 |
| Logistic Regression - balanced | 0.765 | 0.280 | 0.644 | 0.390 |
| Linear SVM - default | 0.894 | 0.665 | 0.183 | 0.287 |
| Linear SVM - balanced | 0.764 | 0.278 | 0.640 | 0.388 |
| Decision Tree - default | 0.824 | 0.276 | 0.310 | 0.292 |
| Decision Tree - tuned | 0.826 | 0.346 | 0.548 | 0.424 |
| Random Forest - default | 0.894 | 0.630 | 0.221 | 0.327 |
| Random Forest - tuned | **0.865** | **0.436** | **0.526** | **0.477** |
| Random Forest - oversampled | 0.838 | 0.373 | 0.566 | 0.450 |
| Balanced Random Forest - tuned | 0.833 | 0.368 | 0.597 | 0.456 |

## Findings and Working Hypothesis

- Logistic Regression and Linear SVM perform similarly. Class weighting increases subscriber recall from about 0.19 to 0.64, while precision decreases to about 0.28.
- A tuned Decision Tree improves validation F1 over the linear models. The tuned Random Forest has the highest validation F1 so far (0.477), ahead of Balanced Random Forest (0.456) and Random Forest oversampling (0.450).
- The default Random Forest overfits strongly (training F1 about 1.000 vs. validation F1 0.327). Tuning reduces this gap (training F1 0.568 vs. validation F1 0.477), but does not remove it.

**Working hypothesis:** nonlinear relationships or feature interactions likely contribute to the stronger tree-model performance, but they are not the only factor. Class imbalance affects the precision-recall tradeoff, while model complexity and possible data noise may also affect generalization. The results support this hypothesis but do not prove it. The raw data includes extreme numeric tails and explicit `unknown` categories; these may complicate learning, but label noise has not been established.

## Project Structure

- `data/raw/` - original dataset.
- `data/processed/scaled/` and `data/processed/unscaled/` - train, validation, and test CSVs.
- `notebooks/eda/data_exploration.ipynb` - exploratory analysis.
- `notebooks/preprocessing/data_preprocessing.ipynb` - cleaning, feature engineering, splitting, encoding, and scaling.
- `notebooks/model_eval/` - model evaluation notebooks and the detailed [model evaluation notes](notebooks/model_eval/README.md).

## Current Status

Model comparisons use validation results only. The test partition remains untouched; evaluate it once after selecting the final model and settings.
