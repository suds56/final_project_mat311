import seaborn as sns
import matplotlib.pyplot as plt


def plot_eda(df):
    sns.countplot(x="Churn", data=df)
    plt.title("Churn Class Distribution")
    plt.show()

    sns.countplot(x="Contract Length", hue="Churn", data=df)
    plt.title("Contract Length vs Churn")
    plt.show()

    sns.countplot(x="Subscription Type", hue="Churn", data=df)
    plt.title("Subscription Type vs Churn")
    plt.show()

    sns.countplot(x="Gender", hue="Churn", data=df)
    plt.title("Gender vs Churn")
    plt.show()

    sns.histplot(x="Support Calls", hue="Churn", data=df, discrete=True)
    plt.title("Support Calls by Churn")
    plt.show()

    sns.histplot(x="Payment Delay", hue="Churn", data=df, discrete=True)
    plt.title("Payment Delay by Churn")
    plt.show()

    sns.histplot(x="Total Spend", hue="Churn", data=df, bins=30)
    plt.title("Total Spend by Churn")
    plt.show()

    sns.histplot(x="Age", hue="Churn", data=df, discrete=True)
    plt.title("Age by Churn")
    plt.show()


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset

    raw = load_dataset("data/raw/train.csv")
    clean = clean_dataset(raw)
    plot_eda(clean)
