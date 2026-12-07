"""Fit a small logistic regression and verify held-out predictions."""

from time import perf_counter

import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    train_x, test_x, train_y, test_y = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target,
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    start = perf_counter()
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    elapsed = perf_counter() - start
    correct = int((predictions == test_y).sum())
    assert predictions.shape == test_y.shape and correct >= 27
    print(f"scikit-learn {sklearn.__version__}: {correct}/{len(test_y)} correct")
    print(f"Fit and predictions: {elapsed:.3f} s")


if __name__ == "__main__":
    main()
