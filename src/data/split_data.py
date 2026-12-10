from sklearn.model_selection import train_test_split

VAL_SIZE = 0.2
SEED = 42


def split_train_val(df, val_size=VAL_SIZE, seed=SEED):
    X = df.drop(columns="Churn")
    y = df["Churn"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=seed, stratify=y
    )
    return X_train, X_val, y_train, y_val


if __name__ == "__main__":
    from .load_data import load_dataset
    from .preprocess import clean_dataset

    df = clean_dataset(load_dataset("data/raw/train.csv"))
    X_train, X_val, y_train, y_val = split_train_val(df)

    print(f"Train:      {X_train.shape}  churn rate {y_train.mean():.4f}")
    print(f"Validation: {X_val.shape}  churn rate {y_val.mean():.4f}")
