# Model Evaluation Flow and Findings

This README summarizes the shared evaluation process, results from each model, and the final working hypothesis. Update it when new experiments are completed.

## Shared Evaluation Flow

1. Notebook 02 creates stratified train, validation, and test partitions (approximately 64%, 16%, and 20%).
2. One-Hot Encoding and `StandardScaler` are fit on training data only. The fitted encoder and scaler transform validation and test data.
3. The processed files are saved in `data/processed/scaled/` and `data/processed/unscaled/`, each with `train.csv`, `validation.csv`, and `test.csv`. The encoded files contain 55 predictors (56 columns including `y`). Preprocessing maps month names to 1?12, infers `year` from month rollovers, and adds a sequential `period` index.
4. Logistic Regression and Linear SVM use scaled data. Decision Tree, Random Forest, Balanced Random Forest, and XGBoost use unscaled data.
5. Hyperparameters are chosen using training and validation data. The test set is reserved for the final comparison below.

The positive class is `yes`. We compare Accuracy, Precision, Recall, and F1-score. F1 is useful here because it balances precision and recall for the minority class. Decision Tree, Random Forest, and Balanced Random Forest searches optimize F1 using non-stratified three-fold K-Fold cross-validation on the training partition. XGBoost uses stratified three-fold cross-validation so each fold keeps approximately the same yes/no proportions as the training data.

The XGBoost baseline and randomized search are documented in [xgboost_classification.ipynb](xgboost_classification.ipynb). XGBoost uses integer targets (`no = 0`, `yes = 1`) and the same saved unscaled features.

## Results by Model

| Model and setting | Validation Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression, default | 0.893 | 0.637 | 0.203 | 0.308 |
| Logistic Regression, balanced class weights | 0.785 | 0.310 | 0.682 | 0.426 |
| Linear SVM, default | 0.894 | 0.670 | 0.189 | 0.295 |
| Linear SVM, balanced class weights | 0.790 | 0.315 | 0.680 | 0.431 |
| Decision Tree, default | 0.837 | 0.323 | 0.362 | 0.341 |
| Decision Tree, tuned | 0.862 | 0.430 | 0.541 | 0.479 |
| Random Forest, default | 0.894 | 0.610 | 0.262 | 0.367 |
| Random Forest, tuned | 0.864 | 0.439 | 0.596 | 0.506 |
| Random Forest, oversampled | 0.851 | 0.409 | 0.615 | 0.492 |
| Balanced Random Forest, tuned | 0.856 | 0.424 | 0.629 | 0.506 |
| XGBoost, baseline | 0.894 | 0.584 | 0.320 | 0.414 |
| XGBoost, tuned | 0.866 | 0.446 | 0.606 | **0.514** |

## Final Test-Set Evaluation

After choosing settings with the training and validation partitions, each configuration was refit on training data and evaluated on the held-out test partition (9,043 customers: 1,058 `yes` and 7,985 `no`). No parameters were selected using test results.

| Model and setting | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression, default | 0.895 | 0.662 | 0.218 | 0.328 | 7,867 | 118 | 827 | 231 |
| Logistic Regression, balanced | 0.786 | 0.308 | 0.664 | 0.421 | 6,404 | 1,581 | 355 | 703 |
| Linear SVM, default | 0.895 | 0.689 | 0.191 | 0.299 | 7,894 | 91 | 856 | 202 |
| Linear SVM, balanced | 0.791 | 0.313 | **0.663** | 0.425 | 6,449 | 1,536 | 357 | 701 |
| Decision Tree, default | 0.838 | 0.324 | 0.354 | 0.339 | 7,203 | 782 | 683 | 375 |
| Decision Tree, tuned | 0.823 | 0.358 | 0.642 | 0.460 | 6,767 | 1,218 | 379 | 679 |
| Random Forest, default | **0.899** | **0.659** | 0.282 | 0.395 | 7,831 | 154 | 760 | 298 |
| Random Forest, tuned | 0.869 | 0.454 | 0.584 | 0.511 | 7,243 | 742 | 440 | 618 |
| Random Forest, oversampled | 0.855 | 0.417 | 0.610 | 0.495 | 7,083 | 902 | 413 | 645 |
| Balanced Random Forest, tuned | 0.848 | 0.403 | 0.628 | 0.491 | 7,002 | 983 | 394 | 664 |
| XGBoost, baseline | 0.897 | 0.618 | 0.305 | 0.409 | 7,785 | 200 | 735 | 323 |
| XGBoost, tuned | 0.868 | 0.451 | 0.607 | **0.518** | 7,204 | 781 | 416 | 642 |

The [test metric comparison](../../reports/figures/test_model_metrics.png) shows the four scores together, while the [confusion-matrix comparison](../../reports/figures/test_confusion_matrices.png) shows the count of each outcome for all configurations. The step-by-step [test evaluation notebook](../../reports/test_set_evaluation.ipynb) walks through loading data, fitting the fixed configurations, evaluating, and plotting. The metric table is also saved as [`test_set_model_results.csv`](../../reports/test_set_model_results.csv).

### Business interpretation of confusion-matrix outcomes

- **True positive (TP):** A likely subscriber is identified and included in outreach. This is a potential subscription opportunity.
- **False positive (FP):** A non-subscriber is targeted. This consumes call-center time and may create unnecessary contact or customer annoyance.
- **False negative (FN):** A prospective subscriber is missed. This can mean foregone subscription revenue.
- **True negative (TN):** A non-subscriber is correctly excluded from targeted outreach, conserving campaign resources.

Tuned XGBoost gives the best test F1 (0.518), finding 642 subscribers and missing 416, while generating 781 false-positive calls. Compared with tuned Random Forest (618 TP, 440 FN, 742 FP), XGBoost detects 24 more subscribers with 39 additional false-positive calls. Balanced Random Forest catches 664 subscribers and misses 394, but produces 983 false positives. The default Random Forest's 89.9% accuracy looks high, but it misses 760 of the 1,058 subscribers. The best operational choice therefore depends on the relative cost of missed opportunities and extra calls.

The test set is reserved for final reporting and must not guide further tuning. Further model selection should use training and validation data or a new holdout set.

## What the Model Comparisons Show

### Linear models

Logistic Regression and Linear SVM had similar validation F1-scores, around 0.31 without class weighting, rising to 0.43 for Linear SVM and 0.43 for Logistic Regression with balanced class weights. This suggests the observed limitation is not specific to Logistic Regression. Balancing shifts the tradeoff toward detecting more subscribers: recall rises substantially while precision falls.

### Decision Tree and Random Forest

The tuned Decision Tree reached validation F1 0.479, above the balanced linear models. The tuned Random Forest and Balanced Random Forest each reached about 0.506, while tuned XGBoost reached 0.514, the highest validation F1. This pattern supports the idea that nonlinear splits or feature interactions are useful.

The default Random Forest overfit severely: training F1 was about 1.000 while validation F1 was 0.367. Tuning improved its generalization: training F1 was 0.559 and validation F1 was 0.506. A gap remains. The Balanced Random Forest reached validation F1 0.506 and the oversampled Random Forest reached 0.492. Both increased recall relative to the tuned standard Random Forest. Oversampling lowered F1 to 0.492; Balanced Random Forest was effectively tied with the standard model (0.5062 vs. 0.5058) despite slightly lower precision.

### XGBoost

The baseline XGBoost model achieved validation F1 0.414. A randomized search over 30 sampled configurations with stratified three-fold cross-validation selected a model with mean CV F1 0.5107. Its training F1 was 0.538 and validation F1 was 0.514, the strongest validation result among the models compared. On the held-out test data, tuned XGBoost reached F1 0.518, compared with 0.511 for tuned Random Forest. Its test recall was 0.607 and precision was 0.451. The tuned model therefore carried its validation improvement to the test set, while still making a substantial number of false-positive predictions.

## Final Working Hypothesis

**Nonlinear relationships or feature interactions probably contribute to the stronger tree-model results, but they are not the only factor limiting performance.** Tuned XGBoost achieved the highest validation and test F1-scores (0.514 and 0.518), and tuned Random Forest also outperformed the two linear models. This supports the nonlinearity hypothesis, but it is not proof: class weighting, model capacity, training procedure, and data characteristics also differ.

Class imbalance is one contributor to low subscriber recall, as weighting and resampling substantially raise recall. However, those methods do not eliminate the precision-recall tradeoff or the Random Forest's generalization gap. 

Data noise may also contribute. The raw dataset contains extreme numeric tails and explicit `unknown` categories. These may complicate learning, but the analysis has not established label noise. Further work can inspect the error patterns and assess whether the model's precision-recall tradeoff fits campaign costs. The test results should remain final reporting only; further tuning requires training and validation data or a new holdout set.

## Updating This README

Append results as new experiments are completed. Record the validation metrics and settings, distinguish evidence from conclusions, and update the final hypothesis when results support or weaken it.
