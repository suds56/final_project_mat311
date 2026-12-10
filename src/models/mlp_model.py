from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

from src.features.build_features import build_preprocessor


def build_mlp_model():
    return make_pipeline(
        build_preprocessor(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            early_stopping=True,
            max_iter=200,
            random_state=42,
        ),
    )
