import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


class FeatureProcessor:
    """
    Handles train/test splitting and class imbalance correction
    using SMOTE (Synthetic Minority Oversampling Technique).
    """

    def __init__(self, X, y, test_size=0.2, random_state=42):
        self.X = X
        self.y = y
        self.test_size = test_size
        self.random_state = random_state

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_resampled = None
        self.y_train_resampled = None

    def split(self):
        """Split data into training and testing sets."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.y  # preserve class ratio in both splits
        )

        print("--- Train/Test Split ---")
        print(f"Training set size:  {self.X_train.shape[0]} samples")
        print(f"Testing set size:   {self.X_test.shape[0]} samples")
        print(f"Fraud in train set: {self.y_train.sum()} cases")
        print(f"Fraud in test set:  {self.y_test.sum()} cases")

        return self

    def apply_smote(self):
        """Apply SMOTE to the training set to handle class imbalance."""
        print("\n--- Applying SMOTE ---")
        print(f"Before SMOTE - Class distribution: {dict(self.y_train.value_counts())}")

        smote = SMOTE(random_state=self.random_state)
        self.X_train_resampled, self.y_train_resampled = smote.fit_resample(
            self.X_train, self.y_train
        )

        unique, counts = np.unique(self.y_train_resampled, return_counts=True)
        print(f"After SMOTE  - Class distribution: {dict(zip(unique, counts))}")
        print(f"Resampled training set size: {self.X_train_resampled.shape[0]} samples")

        return self

    def get_splits(self):
        """Return the original and resampled train/test splits."""
        return (
            self.X_train_resampled,
            self.X_test,
            self.y_train_resampled,
            self.y_test
        )

    def get_test_data(self):
        """Return the test set (unmodified, no SMOTE applied to test)."""
        return self.X_test, self.y_test