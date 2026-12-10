from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.data.split_data import split_train_val
from src.visualization.eda import plot_eda
from src.models.dummy_model import build_dummy_model
from src.models.logreg_model import build_logreg_model
from src.models.mlp_model import build_mlp_model
from src.models.knn_model import build_knn_model
from src.visualization.performance import (
    plot_confusion_matrix,
    metrics_table,
    plot_roc_curves,
)


def main():
    print("---Loading data...")
    raw_train_df = load_dataset("data/raw/train.csv")
    print(f"Raw training dataset shape: {raw_train_df.shape}")

    print("---Cleaning data...")
    clean_train_df = clean_dataset(raw_train_df)

    print("---Creating EDA visuals...")
    plot_eda(clean_train_df)

    print("---Splitting data...")
    X_train, X_val, y_train, y_val = split_train_val(clean_train_df)
    print(f"Training set shape: {X_train.shape}")
    print(f"Validation set shape: {X_val.shape}")

    print("---Training models...")
    dummy_model = build_dummy_model()
    dummy_model.fit(X_train, y_train)

    logreg_model = build_logreg_model()
    logreg_model.fit(X_train, y_train)

    mlp_model = build_mlp_model()
    mlp_model.fit(X_train, y_train)

    knn_model = build_knn_model()
    knn_model.fit(X_train, y_train)

    print("---Evaluating on validation set...")
    y_val_pred_dummy = dummy_model.predict(X_val)
    y_val_pred_logreg = logreg_model.predict(X_val)
    y_val_pred_mlp = mlp_model.predict(X_val)
    y_val_pred_knn = knn_model.predict(X_val)

    val_prob_dummy = dummy_model.predict_proba(X_val)[:, 1]
    val_prob_logreg = logreg_model.predict_proba(X_val)[:, 1]
    val_prob_mlp = mlp_model.predict_proba(X_val)[:, 1]
    val_prob_knn = knn_model.predict_proba(X_val)[:, 1]

    predictions = {
        "Dummy": y_val_pred_dummy,
        "Logistic Regression": y_val_pred_logreg,
        "MLP": y_val_pred_mlp,
        "KNN": y_val_pred_knn,
    }
    probabilities = {
        "Dummy": val_prob_dummy,
        "Logistic Regression": val_prob_logreg,
        "MLP": val_prob_mlp,
        "KNN": val_prob_knn,
    }

    print(metrics_table(y_val, predictions))

    plot_confusion_matrix(y_val, y_val_pred_dummy, "Dummy")
    plot_confusion_matrix(y_val, y_val_pred_logreg, "Logistic Regression")
    plot_confusion_matrix(y_val, y_val_pred_mlp, "MLP")
    plot_confusion_matrix(y_val, y_val_pred_knn, "KNN")

    plot_roc_curves(y_val, probabilities)

    print("Done.")


if __name__ == "__main__":
    main()
