# ai-ml-projects

Machine learning exercises. Algorithms are coded by hand first, then compared with scikit-learn.

| Project | What it does | Result |
|---|---|---|
| [ft_linear_regression](machine-learning-specialization/ft_linear_regression/) | Car price from mileage, linear regression with gradient descent written from scratch | Works, needs feature scaling (learning rate drops to 1e-11 without it) |
| [California Housing](machine-learning-specialization/Hands_On_Machine_Learning_Projects/California_Housing_Prices_Prediction/) | Median house price per district, full scikit-learn pipeline (*Hands-On ML*, ch. 2) | Test RMSE ≈ $41,400 (tuned random forest) |

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r machine-learning-specialization/Hands_On_Machine_Learning_Projects/requirements.txt
jupyter notebook
```

MIT license.
