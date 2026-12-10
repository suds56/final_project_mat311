from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.features.build_features import build_preprocessor


def build_logreg_model():
    return make_pipeline(
        build_preprocessor(),
        LogisticRegression(max_iter=1000),
    )
