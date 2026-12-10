from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Total Spend",
    "Last Interaction",
    "Payment Delay",
]
CAT_COLS = ["Gender", "Subscription Type", "Contract Length"]


def build_preprocessor():
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM_COLS),
        (OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    )
