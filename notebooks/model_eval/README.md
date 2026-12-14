# Model Evaluation Flow and Findings

This README summarizes the shared evaluation process, results from each model, and the final working hypothesis. Update it when new experiments are completed.

## Shared Evaluation Flow

1. Notebook 02 creates stratified train, validation, and test partitions (approximately 64%, 16%, and 20%).
2. One-Hot Encoding and `StandardScaler` are fit on training data only. The fitted encoder and scaler transform validation and test data.
3. The processed files are saved in `data/processed/scaled/` and `data/processed/unscaled/`, each with `train.csv`, `validation.csv`, and `test.csv`.
4. Logistic Regression, Linear SVM, and the neural network use scaled data. Decision Tree, Random Forest, and Balanced Random Forest use unscaled data.
5. Hyperparameters are chosen using training and validation data. The test set remains untouched until final evaluation.

The positive class is `yes`. We compare Accuracy, Precision, Recall, and F1-score. F1 is useful here because it balances precision and recall for the minority class. Random Forest, Balanced Random Forest, and Decision Tree searches optimize F1 using non-stratified three-fold K-Fold cross-validation on the training partition.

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
| Neural network, 20 epochs, learning rate 0.1 | 0.895 | 0.660 | 0.209 | 0.318 |

The neural network's best learning rate by minimum validation loss was 0.1. Its validation metrics were calculated at a 0.5 probability threshold. This initial two-hidden-layer network did not outperform the tuned tree models or the balanced linear models on F1. The test set has not been evaluated.

## What the Model Comparisons Show

### Linear models

Logistic Regression and Linear SVM had similar validation F1-scores, both around 0.29 without class weighting and 0.39 with balanced class weights. This suggests the observed limitation is not specific to Logistic Regression. Balancing shifts the tradeoff toward detecting more subscribers: recall rises substantially while precision falls.

### Decision Tree and Random Forest

The tuned Decision Tree reached validation F1 0.424, above the balanced linear models. The tuned Random Forest reached 0.477, the best validation F1 so far. This pattern supports the idea that nonlinear splits or feature interactions are useful, and that combining trees improves performance over one tree.

The default Random Forest overfit severely: training F1 was about 1.000 while validation F1 was 0.327. Tuning improved its generalization: training F1 was 0.568 and validation F1 was 0.477. A gap remains. The Balanced Random Forest reached validation F1 0.456 and the oversampled Random Forest reached 0.450. Both increased recall relative to the tuned standard Random Forest, but their lower precision reduced overall F1.

### Neural network

The initial neural network used 64 and 32 ReLU hidden units, a single output logit, `BCEWithLogitsLoss`, SGD, and 20 epochs. Of the tested learning rates (0.1, 0.01, 0.001, and 0.0001), 0.1 had the lowest validation loss. The resulting F1 of 0.318 was close to the unweighted linear baselines and below the balanced linear and tuned tree models. This first experiment does not rule out neural networks; it shows this architecture and training setup did not improve results in the current run.

## Final Working Hypothesis

**Nonlinear relationships or feature interactions probably contribute to the stronger tree-model results, but they are not the only factor limiting performance.** The tuned Decision Tree and Random Forest outperform the two linear models, with Random Forest highest. That supports the nonlinearity hypothesis, but it is not proof: class weighting, model capacity, training procedure, and data characteristics also differ.

Class imbalance is one contributor to low subscriber recall, as weighting and resampling substantially raise recall. However, those methods do not eliminate the precision-recall tradeoff or the Random Forest's generalization gap. The initial neural network also failed to outperform the tree models, so nonlinearity alone does not guarantee better performance.

Data noise may also contribute. The raw dataset contains extreme numeric tails and explicit `unknown` categories. These may complicate learning, but the analysis has not established label noise. The next step is to inspect error patterns and, after model selection, evaluate the chosen model once on the untouched test set.

## Updating This README

Append results as new experiments are completed. Record the validation metrics and settings, distinguish evidence from conclusions, and update the final hypothesis when results support or weaken it.
