from sklearn.dummy import DummyClassifier


def build_dummy_model():
    return DummyClassifier(strategy="most_frequent")
