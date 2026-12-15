# Bank Marketing Subscription Classifier

This project predicts whether a bank customer subscribes to a term deposit (`y = yes`) using the UCI Bank Marketing `bank-full.csv` dataset. It compares linear models with tree-based and boosted-tree classifiers.

## Evaluation Flow

- The preprocessing notebook creates stratified train, validation, and test partitions (about 64%, 16%, and 20%).
- One-Hot Encoding and `StandardScaler` are fit on the training partition only. The fitted transformations are then applied to validation and test data.
- Logistic Regression and Linear SVM use scaled features. Decision Tree, Random Forest, and XGBoost use unscaled features.
- Hyperparameters are selected using training and validation data. The held-out test set is used only for the final comparison below.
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
| Random Forest - tuned | 0.865 | 0.436 | 0.526 | 0.477 |
| Random Forest - oversampled | 0.838 | 0.373 | 0.566 | 0.450 |
| Balanced Random Forest - tuned | 0.833 | 0.368 | 0.597 | 0.456 |
| XGBoost - baseline | 0.894 | 0.599 | 0.287 | 0.388 |
| XGBoost - tuned | 0.865 | 0.441 | 0.583 | **0.502** |

## Final Test-Set Evaluation

After model selection using training and validation data, all twelve configurations were refit on the training partition and evaluated on the untouched test partition (9,043 customers: 1,058 subscriptions and 7,985 non-subscriptions). The test results are the final comparison; the test set was not used to select parameters.

![Test accuracy, precision, recall, and F1-score for all model configurations](reports/figures/test_model_metrics.png)

![Test confusion matrices for all model configurations](reports/figures/test_confusion_matrices.png)

| Model | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression - default | 0.893 | 0.655 | 0.180 | 0.282 | 7,885 | 100 | 868 | 190 |
| Logistic Regression - balanced | 0.768 | 0.285 | 0.648 | 0.396 | 6,263 | 1,722 | 372 | 686 |
| Linear SVM - default | 0.893 | 0.649 | 0.187 | 0.291 | 7,878 | 107 | 860 | 198 |
| Linear SVM - balanced | 0.770 | 0.287 | **0.650** | 0.398 | 6,275 | 1,710 | 370 | 688 |
| Decision Tree - default | 0.830 | 0.302 | 0.347 | 0.323 | 7,136 | 849 | 691 | 367 |
| Decision Tree - tuned | 0.816 | 0.334 | 0.574 | 0.422 | 6,775 | 1,210 | 451 | 607 |
| Random Forest - default | **0.896** | **0.670** | 0.224 | 0.336 | 7,868 | 117 | 821 | 237 |
| Random Forest - tuned | 0.871 | 0.454 | 0.520 | 0.485 | 7,324 | 661 | 508 | 550 |
| Random Forest - oversampled | 0.848 | 0.395 | 0.559 | 0.463 | 7,080 | 905 | 467 | 591 |
| Balanced Random Forest - tuned | 0.842 | 0.385 | 0.593 | 0.467 | 6,984 | 1,001 | 431 | 627 |
| XGBoost - baseline | 0.895 | 0.612 | 0.269 | 0.374 | 7,804 | 181 | 773 | 285 |
| XGBoost - tuned | 0.868 | 0.448 | 0.560 | **0.498** | 7,254 | 731 | 465 | 593 |

For a subscription campaign, a **true positive (TP)** is a prospective subscriber correctly identified for outreach, while a **false positive (FP)** is a non-subscriber contacted unnecessarily, using staff time and potentially annoying the customer. A **false negative (FN)** is a prospective subscriber the model misses, which can mean lost subscription revenue. A **true negative (TN)** is a non-subscriber correctly left off a targeted campaign, conserving outreach resources.

Tuned XGBoost has the highest test F1 (0.498): it finds 593 of 1,058 subscribers (TP), misses 465 (FN), and flags 731 non-subscribers (FP). Compared with tuned Random Forest, it finds 43 more subscribers while producing 70 more false-positive calls. Balanced Random Forest finds 627 subscribers and misses 431, but makes 1,001 false-positive calls. The default Random Forest has 89.6% accuracy but misses 821 subscribers; this shows why accuracy alone is a poor campaign objective for this imbalanced target. The preferred model depends on the relative business cost of missed subscribers and additional outreach. The step-by-step [test evaluation notebook](reports/test_set_evaluation.ipynb) contains the setup, metric table, and plots.

The test set is now used for final reporting only. Do not use these results to tune parameters; any further model selection should use training and validation data or a new holdout set.

## Findings and Working Hypothesis

- Logistic Regression and Linear SVM perform similarly. Class weighting increases subscriber recall from about 0.19 to 0.64, while precision decreases to about 0.28.
- A tuned Decision Tree improves validation F1 over the linear models. Tuned XGBoost has the highest validation F1 (0.502), ahead of tuned Random Forest (0.477), Balanced Random Forest (0.456), and Random Forest oversampling (0.450).
- The default Random Forest overfits strongly (training F1 about 1.000 vs. validation F1 0.327). Tuning reduces this gap (training F1 0.568 vs. validation F1 0.477), but does not remove it.

**Working hypothesis:** nonlinear relationships or feature interactions likely contribute to the stronger tree-model performance, but they are not the only factor. Tuned XGBoost leads on both validation and test F1 (0.502 and 0.498), supporting the usefulness of boosted nonlinear trees in this dataset. This is evidence, not proof: class weighting, model capacity, and training procedures also differ. Class imbalance affects the precision-recall tradeoff, while model complexity and possible data noise may also affect generalization. The raw data includes extreme numeric tails and explicit `unknown` categories; these may complicate learning, but label noise has not been established.

## Project Structure

- `data/raw/` - original dataset.
- `data/processed/scaled/` and `data/processed/unscaled/` - train, validation, and test CSVs.
- `notebooks/eda/data_exploration.ipynb` - exploratory analysis.
- `notebooks/preprocessing/data_preprocessing.ipynb` - cleaning, feature engineering, splitting, encoding, and scaling.
- `notebooks/model_eval/xgboost_classification.ipynb` - XGBoost baseline and randomized hyperparameter search.
- `notebooks/model_eval/` - model evaluation notebooks and the detailed [model evaluation notes](notebooks/model_eval/README.md).
- `reports/test_set_evaluation.ipynb` - final test-set comparison for all twelve model configurations.

## Current Status

The twelve configurations have now been compared on the held-out test partition after selection using training and validation data. The test results are for final reporting only; any additional tuning should use training and validation data or a new holdout set.
