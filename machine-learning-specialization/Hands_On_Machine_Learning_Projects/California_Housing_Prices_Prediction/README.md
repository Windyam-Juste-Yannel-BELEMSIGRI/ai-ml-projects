# California Housing price prediction

End-to-end project from chapter 2 of *Hands-On Machine Learning* (Aurélien Géron): predict the median house value of a California district (1990 census). Supervised regression, measured with RMSE.

## Steps

1. Frame the problem, pick RMSE.
2. Look at the data: missing `total_bedrooms`, capped values, skewed distributions.
3. Set aside a 20% test set, stratified on income, before exploring.
4. Explore: map, correlations, new ratios (`bedrooms_ratio`, `rooms_per_house`, `people_per_house`).
5. One scikit-learn pipeline for all preprocessing: imputation, one-hot, log, scaling, and similarity to 10 geographic clusters (custom K-means + RBF transformer). 24 features.
6. Compare models with 10-fold cross-validation.
7. Tune the random forest (`GridSearchCV`, then `RandomizedSearchCV`).
8. Evaluate once on the test set, save with `joblib`.

## Results

| Model | Cross-validation RMSE |
|---|---|
| Linear regression | ~$70,000 (underfits) |
| Decision tree | ~$67,000 (overfits, $0 on train) |
| Random forest | ~$47,100 |
| HistGradientBoosting | ~$45,400 |
| Tuned random forest | ~$42,100 |

Test set, final model: RMSE ≈ $41,400 (95% CI $39,500 to $43,700). Top feature: median income (~19%), then `INLAND`.

## Run

```bash
cd machine-learning-specialization/Hands_On_Machine_Learning_Projects
pip install -r requirements.txt
jupyter notebook California_Housing_Prices_Prediction/california_housing_complet.ipynb
```

About 5 minutes, mostly hyperparameter search. `datasets/` and `models/` (~150 MB) are not in git.
