import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
from sklearn.preprocessing import StandardScaler
matplotlib.use('Agg')  # Use non-interactive backend for plotting
class DataPreprocessor:
    """
    Handles loading, exploratory data analysis, and preprocessing
    of the Credit Card Fraud Detection dataset.
    """

    def __init__(self, filepath):
        self.filepath = filepath
        self.df = None
        self.X = None
        self.y = None
        self.scaler = StandardScaler()

    def load_data(self):
        """Load the dataset from the given filepath."""
        self.df = pd.read_csv(self.filepath)
        print(f"Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self

    def eda(self):
        """Perform exploratory data analysis."""

        print("\n--- Basic Info ---")
        print(self.df.info())

        print("\n--- Missing Values ---")
        missing = self.df.isnull().sum()
        print(missing[missing > 0] if missing.any() else "No missing values found.")

        print("\n--- Class Distribution ---")
        counts = self.df['Class'].value_counts()
        print(f"Legitimate transactions: {counts[0]}")
        print(f"Fraudulent transactions:  {counts[1]}")
        print(f"Fraud percentage: {counts[1] / len(self.df) * 100:.4f}%")

        # Plot class distribution
        plt.figure(figsize=(6, 4))
        sns.countplot(x='Class', data=self.df)
        plt.title("Class Distribution (0 = Legitimate, 1 = Fraud)")
        plt.xlabel("Class")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig("reports/class_distribution.png")
        plt.show()
        print("Saved: reports/class_distribution.png")

        # Plot transaction amount distribution
        plt.figure(figsize=(8, 4))
        sns.histplot(self.df['Amount'], bins=50, kde=True)
        plt.title("Transaction Amount Distribution")
        plt.xlabel("Amount")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig("reports/amount_distribution.png")
        plt.show()
        print("Saved: reports/amount_distribution.png")

        # Correlation heatmap (sampled for readability)
        plt.figure(figsize=(14, 10))
        corr = self.df.sample(frac=0.1, random_state=42).corr()
        sns.heatmap(corr, cmap='coolwarm', center=0, linewidths=0.5)
        plt.title("Feature Correlation Heatmap (10% sample)")
        plt.tight_layout()
        plt.savefig("reports/correlation_heatmap.png")
        plt.show()
        print("Saved: reports/correlation_heatmap.png")

        return self

    def preprocess(self):
        """Scale Amount and Time, drop originals, split X and y."""

        # Scale Amount and Time (V1-V28 are already PCA transformed)
        self.df['scaled_amount'] = self.scaler.fit_transform(
            self.df['Amount'].values.reshape(-1, 1)
        )
        self.df['scaled_time'] = self.scaler.fit_transform(
            self.df['Time'].values.reshape(-1, 1)
        )

        # Drop original Amount and Time columns
        self.df.drop(['Amount', 'Time'], axis=1, inplace=True)

        # Split features and target
        self.X = self.df.drop('Class', axis=1)
        self.y = self.df['Class']

        print("\nPreprocessing complete.")
        print(f"Features shape: {self.X.shape}")
        print(f"Target shape: {self.y.shape}")

        return self

    def get_data(self):
        """Return features and target."""
        return self.X, self.y