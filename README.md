# Customer Churn Prediction

This experiment is intended to test multiple classifiers on the same validation set based around the question of whether or not a customer will churn. It contains:
- A dummy baseline
- logistic regression
- MLP neural network
- k-nearest neighbors

## Project layout

```
data/raw/        train.csv and test.csv
notebooks/       one notebook per model, plus model_comparison.ipynb
src/             the notebook code organized into modules (used by main.py)
main.py          runs the full pipeline from src/
```

## Running the notebooks

Run the four model notebooks first, in any order:

- `dummy_baseline.ipynb`
- `logreg.ipynb`
- `mlp.ipynb`
- `knn.ipynb`

Each one saves its validation predictions to `reports/val_predictions/`.
**`model_comparison.ipynb` reads those files, so run it last.** The KNN
notebook takes a few minutes.

Be sure to run each of the model notebooks first before running `model_comparison.ipynb` as those models save their predictions to `reports/val_predictions/` so that way you don't need to keep retraining everytime we run `model_comparison.ipynb`.

## Running main.py

From the project folder:

```
python main.py
```
