# Model Evaluation Flow and Findings

This README tracks the modeling sequence, the hypotheses being tested, and the interpretation of results. Extend it as new models are implemented.

## Shared Evaluation Flow

1. Notebook 02 creates stratified train, validation, and test partitions (approximately 64%, 16%, and 20%).
2. One-Hot Encoding and StandardScaler are fit on the training partition only. The fitted encoder and scaler transform validation and test data.
3. The processed files are saved in `data/processed/scaled/` and `data/processed/unscaled/`, each with `train.csv`, `validation.csv`, and `test.csv`.
4. Logistic Regression and Linear SVM use the scaled data. Random Forest uses the unscaled data.
5. Model selection uses training and validation data. The test set remains untouched until the final model is selected.

The positive class is `yes`. The shared evaluation metrics are Accuracy, Precision, Recall, and F1-score. F1-score is used to select hyperparameters because it balances precision and recall for the minority class. Random Forest hyperparameters are selected with `RandomizedSearchCV` on the training partition; the current search uses non-stratified three-fold `KFold` cross-validation.

## Model Progression and Interpretation

### Logistic Regression

The default model had validation accuracy of 0.895 and F1-score of 0.303, but recall was only 0.195. Accuracy is misleading here: predicting `no` for every customer would be about 0.883 accurate because the target is imbalanced.

With balanced class weights, validation recall increased to 0.644 and F1-score to 0.390, while precision fell to 0.280. This shows that class weighting helps detect more subscribers, with a substantial increase in false positives. Random oversampling showed a similar precision-recall tradeoff.

### Linear SVM

Linear SVM performed similarly to Logistic Regression. With balanced class weights, its validation F1-score was 0.388, compared with 0.390 for Logistic Regression. This supports the idea that the limitation may be shared by linear decision boundaries rather than specific to Logistic Regression. It does not by itself establish that the data relationships are nonlinear.

### Random Forest

The default Random Forest overfit strongly: training F1-score was 1.000 while validation F1-score was 0.327. After randomized hyperparameter search, training F1-score was 0.568 and validation F1-score was 0.477. The gap remains, but tuning improved validation F1 by about 0.150 over the default model.

The best of 30 sampled configurations had mean cross-validation F1-score of 0.469. Its parameters were `n_estimators=300`, `min_samples_split=40`, `min_samples_leaf=2`, `max_samples=0.5`, `max_features=None`, `max_depth=None`, and `class_weight="balanced_subsample"`.

The tuned Random Forest's validation F1-score exceeded the balanced Logistic Regression and Linear SVM results (0.390 and 0.388). This is evidence that the added flexibility of a tree ensemble may be useful, including for nonlinear relationships or feature interactions, but it does not prove that nonlinearity is the only cause.

Balancing alternatives did not outperform the tuned standard Random Forest on validation F1:

| Model approach | Validation precision | Validation recall | Validation F1 |
| --- | ---: | ---: | ---: |
| Tuned Random Forest | 0.436 | 0.526 | 0.477 |
| Random Forest with oversampling | 0.373 | 0.566 | 0.450 |
| Balanced Random Forest | 0.368 | 0.597 | 0.456 |

Oversampling and Balanced Random Forest raised recall but lowered precision and F1. Class imbalance affects the operating tradeoff, but balancing alone has not removed the Random Forest's generalization gap.

## Current Hypotheses

1. **Nonlinear relationships or feature interactions may contribute to the linear models' limitations.** Logistic Regression and Linear SVM performed similarly, while the tuned Random Forest performed better. This supports the hypothesis, but differences in model structure and class weighting mean it is not a conclusive test.
2. **Class imbalance is not the only cause of the generalization gap.** Weighting and resampling change recall and precision, but have not improved validation F1 beyond the tuned Random Forest.
3. **Model complexity and data noise may also affect generalization.** The default Random Forest's near-perfect training score and weaker validation score suggest overfitting. The raw data also has extreme numeric tails and explicit `unknown` categories. These may complicate learning, but the current analysis does not establish label noise.

## Next Model: Neural Network

A neural network is the next planned model. It has not been implemented yet. When it is added, document its input preprocessing, model design, experiments, validation results, and interpretation here. Use the same train/validation/test partitions and metrics for fair comparison, and keep the test set untouched until final model selection.

## Updating This README

Append findings as new experiments are completed. Record the validation metrics and relevant settings, distinguish evidence from conclusions, and update the hypotheses when new results support or weaken them.
