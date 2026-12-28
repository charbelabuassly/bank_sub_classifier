# Model Evaluation Flow and Findings

This README summarizes the shared evaluation process, results from each model, and the final working hypothesis. Update it when new experiments are completed.

## Shared Evaluation Flow

1. Notebook 02 creates stratified train, validation, and test partitions (approximately 64%, 16%, and 20%).
2. One-Hot Encoding and `StandardScaler` are fit on training data only. The fitted encoder and scaler transform validation and test data.
3. The processed files are saved in `data/processed/scaled/` and `data/processed/unscaled/`, each with `train.csv`, `validation.csv`, and `test.csv`.
4. Logistic Regression and Linear SVM use scaled data. Decision Tree, Random Forest, Balanced Random Forest, and XGBoost use unscaled data.
5. Hyperparameters are chosen using training and validation data. The test set is reserved for the final comparison below.

The positive class is `yes`. We compare Accuracy, Precision, Recall, and F1-score. F1 is useful here because it balances precision and recall for the minority class. Decision Tree, Random Forest, and Balanced Random Forest searches optimize F1 using non-stratified three-fold K-Fold cross-validation on the training partition. XGBoost uses stratified three-fold cross-validation so each fold keeps approximately the same yes/no proportions as the training data.

The XGBoost baseline and randomized search are documented in [xgboost_classification.ipynb](xgboost_classification.ipynb). XGBoost uses integer targets (`no = 0`, `yes = 1`) and the same saved unscaled features.

## Results by Model

| Model and setting | Validation Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression, default | 0.895 | 0.676 | 0.195 | 0.303 |
| Logistic Regression, balanced class weights | 0.765 | 0.280 | 0.644 | 0.390 |
| Linear SVM, default | 0.894 | 0.665 | 0.183 | 0.287 |
| Linear SVM, balanced class weights | 0.764 | 0.278 | 0.640 | 0.388 |
| Decision Tree, default | 0.824 | 0.276 | 0.310 | 0.292 |
| Decision Tree, tuned | 0.826 | 0.346 | 0.548 | 0.424 |
| Random Forest, default | 0.894 | 0.630 | 0.221 | 0.327 |
| Random Forest, tuned | 0.865 | 0.436 | 0.526 | 0.477 |
| Random Forest, oversampled | 0.838 | 0.373 | 0.566 | 0.450 |
| Balanced Random Forest, tuned | 0.833 | 0.368 | 0.597 | 0.456 |
| XGBoost, baseline | 0.894 | 0.599 | 0.287 | 0.388 |
| XGBoost, tuned | 0.865 | 0.441 | 0.583 | **0.502** |

## Final Test-Set Evaluation

After choosing settings with the training and validation partitions, each configuration was refit on training data and evaluated on the held-out test partition (9,043 customers: 1,058 `yes` and 7,985 `no`). No parameters were selected using test results.

| Model and setting | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression, default | 0.893 | 0.655 | 0.180 | 0.282 | 7,885 | 100 | 868 | 190 |
| Logistic Regression, balanced | 0.768 | 0.285 | 0.648 | 0.396 | 6,263 | 1,722 | 372 | 686 |
| Linear SVM, default | 0.893 | 0.649 | 0.187 | 0.291 | 7,878 | 107 | 860 | 198 |
| Linear SVM, balanced | 0.770 | 0.287 | **0.650** | 0.398 | 6,275 | 1,710 | 370 | 688 |
| Decision Tree, default | 0.830 | 0.302 | 0.347 | 0.323 | 7,136 | 849 | 691 | 367 |
| Decision Tree, tuned | 0.816 | 0.334 | 0.574 | 0.422 | 6,775 | 1,210 | 451 | 607 |
| Random Forest, default | **0.896** | **0.670** | 0.224 | 0.336 | 7,868 | 117 | 821 | 237 |
| Random Forest, tuned | 0.871 | 0.454 | 0.520 | 0.485 | 7,324 | 661 | 508 | 550 |
| Random Forest, oversampled | 0.848 | 0.395 | 0.559 | 0.463 | 7,080 | 905 | 467 | 591 |
| Balanced Random Forest, tuned | 0.842 | 0.385 | 0.593 | 0.467 | 6,984 | 1,001 | 431 | 627 |
| XGBoost, baseline | 0.895 | 0.612 | 0.269 | 0.374 | 7,804 | 181 | 773 | 285 |
| XGBoost, tuned | 0.868 | 0.448 | 0.560 | **0.498** | 7,254 | 731 | 465 | 593 |

The [test metric comparison](../../reports/figures/test_model_metrics.png) shows the four scores together, while the [confusion-matrix comparison](../../reports/figures/test_confusion_matrices.png) shows the count of each outcome for all configurations. The step-by-step [test evaluation notebook](../../reports/test_set_evaluation.ipynb) walks through loading data, fitting the fixed configurations, evaluating, and plotting. The metric table is also saved as [`test_set_model_results.csv`](../../reports/test_set_model_results.csv).

### Business interpretation of confusion-matrix outcomes

- **True positive (TP):** A likely subscriber is identified and included in outreach. This is a potential subscription opportunity.
- **False positive (FP):** A non-subscriber is targeted. This consumes call-center time and may create unnecessary contact or customer annoyance.
- **False negative (FN):** A prospective subscriber is missed. This can mean foregone subscription revenue.
- **True negative (TN):** A non-subscriber is correctly excluded from targeted outreach, conserving campaign resources.

Tuned XGBoost gives the best test F1 (0.498), finding 593 subscribers and missing 465, while generating 731 false-positive calls. Compared with tuned Random Forest (550 TP, 508 FN, 661 FP), XGBoost detects 43 more subscribers with 70 additional false-positive calls. Balanced Random Forest catches 627 subscribers and misses 431, but produces 1,001 false positives. The default Random Forest's 89.6% accuracy looks high, but it misses 821 of the 1,058 subscribers. The best operational choice therefore depends on the relative cost of missed opportunities and extra calls.

The test set is reserved for final reporting and must not guide further tuning. Further model selection should use training and validation data or a new holdout set.

## What the Model Comparisons Show

### Linear models

Logistic Regression and Linear SVM had similar validation F1-scores, both around 0.29 without class weighting and 0.39 with balanced class weights. This suggests the observed limitation is not specific to Logistic Regression. Balancing shifts the tradeoff toward detecting more subscribers: recall rises substantially while precision falls.

### Decision Tree and Random Forest

The tuned Decision Tree reached validation F1 0.424, above the balanced linear models. The tuned Random Forest reached 0.477, and tuned XGBoost reached 0.502, the highest validation F1 so far. This pattern supports the idea that nonlinear splits or feature interactions are useful.

The default Random Forest overfit severely: training F1 was about 1.000 while validation F1 was 0.327. Tuning improved its generalization: training F1 was 0.568 and validation F1 was 0.477. A gap remains. The Balanced Random Forest reached validation F1 0.456 and the oversampled Random Forest reached 0.450. Both increased recall relative to the tuned standard Random Forest, but their lower precision reduced overall F1.

### XGBoost

The baseline XGBoost model achieved validation F1 0.388. A randomized search over 30 sampled configurations with stratified three-fold cross-validation selected a model with mean CV F1 0.4797. Its training F1 was 0.530 and validation F1 was 0.502, the strongest validation result among the models compared. On the held-out test data, tuned XGBoost reached F1 0.498, compared with 0.485 for tuned Random Forest. Its test recall was 0.560 and precision was 0.448. The tuned model therefore carried its validation improvement to the test set, while still making a substantial number of false-positive predictions.

## Final Working Hypothesis

**Nonlinear relationships or feature interactions probably contribute to the stronger tree-model results, but they are not the only factor limiting performance.** Tuned XGBoost achieved the highest validation and test F1-scores (0.502 and 0.498), and tuned Random Forest also outperformed the two linear models. This supports the nonlinearity hypothesis, but it is not proof: class weighting, model capacity, training procedure, and data characteristics also differ.

Class imbalance is one contributor to low subscriber recall, as weighting and resampling substantially raise recall. However, those methods do not eliminate the precision-recall tradeoff or the Random Forest's generalization gap. 

Data noise may also contribute. The raw dataset contains extreme numeric tails and explicit `unknown` categories. These may complicate learning, but the analysis has not established label noise. Further work can inspect the error patterns and assess whether the model's precision-recall tradeoff fits campaign costs. The test results should remain final reporting only; further tuning requires training and validation data or a new holdout set.

## Updating This README

Append results as new experiments are completed. Record the validation metrics and settings, distinguish evidence from conclusions, and update the final hypothesis when results support or weaken it.
