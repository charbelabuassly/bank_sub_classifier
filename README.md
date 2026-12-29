# Bank Marketing Subscription Classifier

This project predicts whether a bank customer subscribes to a term deposit (`y = yes`) using the UCI Bank Marketing `bank-full.csv` dataset. It compares linear models with tree-based and boosted-tree classifiers. Preprocessing converts the month to a numeric value and derives `year` and a sequential `period` index from the chronologically ordered rows. The encoded split files contain 55 predictors (56 columns including `y`).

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
| Logistic Regression - default | 0.893 | 0.637 | 0.203 | 0.308 |
| Logistic Regression - balanced | 0.785 | 0.310 | 0.682 | 0.426 |
| Linear SVM - default | 0.894 | 0.670 | 0.189 | 0.295 |
| Linear SVM - balanced | 0.790 | 0.315 | 0.680 | 0.431 |
| Decision Tree - default | 0.837 | 0.323 | 0.362 | 0.341 |
| Decision Tree - tuned | 0.862 | 0.430 | 0.541 | 0.479 |
| Random Forest - default | 0.894 | 0.610 | 0.262 | 0.367 |
| Random Forest - tuned | 0.864 | 0.439 | 0.596 | 0.506 |
| Random Forest - oversampled | 0.851 | 0.409 | 0.615 | 0.492 |
| Balanced Random Forest - tuned | 0.856 | 0.424 | 0.629 | 0.506 |
| XGBoost - baseline | 0.894 | 0.584 | 0.320 | 0.414 |
| XGBoost - tuned | 0.866 | 0.446 | 0.606 | **0.514** |

## Final Test-Set Evaluation

After model selection using training and validation data, all twelve configurations were refit on the training partition and evaluated on the untouched test partition (9,043 customers: 1,058 subscriptions and 7,985 non-subscriptions). The test results are the final comparison; the test set was not used to select parameters.

![Test accuracy, precision, recall, and F1-score for all model configurations](reports/figures/test_model_metrics.png)

![Test confusion matrices for all model configurations](reports/figures/test_confusion_matrices.png)

| Model | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression - default | 0.895 | 0.662 | 0.218 | 0.328 | 7,867 | 118 | 827 | 231 |
| Logistic Regression - balanced | 0.786 | 0.308 | 0.664 | 0.421 | 6,404 | 1,581 | 355 | 703 |
| Linear SVM - default | 0.895 | 0.689 | 0.191 | 0.299 | 7,894 | 91 | 856 | 202 |
| Linear SVM - balanced | 0.791 | 0.313 | **0.663** | 0.425 | 6,449 | 1,536 | 357 | 701 |
| Decision Tree - default | 0.838 | 0.324 | 0.354 | 0.339 | 7,203 | 782 | 683 | 375 |
| Decision Tree - tuned | 0.823 | 0.358 | 0.642 | 0.460 | 6,767 | 1,218 | 379 | 679 |
| Random Forest - default | **0.899** | **0.659** | 0.282 | 0.395 | 7,831 | 154 | 760 | 298 |
| Random Forest - tuned | 0.869 | 0.454 | 0.584 | 0.511 | 7,243 | 742 | 440 | 618 |
| Random Forest - oversampled | 0.855 | 0.417 | 0.610 | 0.495 | 7,083 | 902 | 413 | 645 |
| Balanced Random Forest - tuned | 0.848 | 0.403 | 0.628 | 0.491 | 7,002 | 983 | 394 | 664 |
| XGBoost - baseline | 0.897 | 0.618 | 0.305 | 0.409 | 7,785 | 200 | 735 | 323 |
| XGBoost - tuned | 0.868 | 0.451 | 0.607 | **0.518** | 7,204 | 781 | 416 | 642 |

For a subscription campaign, a **true positive (TP)** is a prospective subscriber correctly identified for outreach, while a **false positive (FP)** is a non-subscriber contacted unnecessarily, using staff time and potentially annoying the customer. A **false negative (FN)** is a prospective subscriber the model misses, which can mean lost subscription revenue. A **true negative (TN)** is a non-subscriber correctly left off a targeted campaign, conserving outreach resources.

Tuned XGBoost has the highest test F1 (0.518): it finds 642 of 1,058 subscribers (TP), misses 416 (FN), and flags 781 non-subscribers (FP). Compared with tuned Random Forest, it finds 24 more subscribers while producing 39 more false-positive calls. Balanced Random Forest finds 664 subscribers and misses 394, but makes 983 false-positive calls. The default Random Forest has 89.9% accuracy but misses 760 subscribers; this shows why accuracy alone is a poor campaign objective for this imbalanced target. The preferred model depends on the relative business cost of missed subscribers and additional outreach. The step-by-step [test evaluation notebook](reports/test_set_evaluation.ipynb) contains the setup, metric table, and plots.

The test set is now used for final reporting only. Do not use these results to tune parameters; any further model selection should use training and validation data or a new holdout set.

## Findings and Working Hypothesis

- Logistic Regression and Linear SVM perform similarly. Class weighting increases subscriber recall from about 0.20 to 0.68 for Logistic Regression and 0.19 to 0.68 for Linear SVM, while precision decreases to about 0.31.
- A tuned Decision Tree improves validation F1 over the linear models. Tuned XGBoost has the highest validation F1 (0.514), narrowly ahead of tuned Random Forest (0.506) and Balanced Random Forest (0.506), followed by Random Forest oversampling (0.492).
- The default Random Forest overfits strongly (training F1 about 1.000 vs. validation F1 0.367). Tuning reduces this gap (training F1 0.559 vs. validation F1 0.506), but does not remove it.

**Working hypothesis:** nonlinear relationships or feature interactions likely contribute to the stronger tree-model performance, but they are not the only factor. Tuned XGBoost leads on both validation and test F1 (0.514 and 0.518), supporting the usefulness of boosted nonlinear trees in this dataset. This is evidence, not proof: class weighting, model capacity, and training procedures also differ. Class imbalance affects the precision-recall tradeoff, while model complexity and possible data noise may also affect generalization. The raw data includes extreme numeric tails and explicit `unknown` categories; these may complicate learning, but label noise has not been established.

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
