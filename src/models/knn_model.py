from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from src.features.build_features import build_preprocessor


def build_knn_model(n_neighbors=51):
    return make_pipeline(
        build_preprocessor(),
        KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1),
    )
