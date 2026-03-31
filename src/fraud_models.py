import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV


class FraudDetectionModels:
    """
    Handles training and hyperparameter tuning for three models:
    - Logistic Regression (baseline)
    - Random Forest (ensemble)
    - Feedforward Neural Network / MLP (deep learning)
    """

    def __init__(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
        self.models = {}

    def train_logistic_regression(self):
        """Train Logistic Regression with grid search hyperparameter tuning."""
        print("\n--- Training Logistic Regression ---")

        param_grid = {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear']
        }

        lr = LogisticRegression(random_state=42, max_iter=1000)
        grid_search = GridSearchCV(
            lr,
            param_grid,
            cv=3,
            scoring='f1',
            n_jobs=1,
            verbose=1
        )
        grid_search.fit(self.X_train, self.y_train)

        self.models['logistic_regression'] = grid_search.best_estimator_
        print(f"Best params: {grid_search.best_params_}")
        print(f"Best F1 (CV): {grid_search.best_score_:.4f}")

        return self

    def train_random_forest(self):
        """Train Random Forest with reduced grid for efficiency."""
        print("\n--- Training Random Forest ---")

        param_grid = {
            'n_estimators': [100],
            'max_depth': [10],
            'min_samples_split': [2]
        }

        rf = RandomForestClassifier(random_state=42, n_jobs=1)
        grid_search = GridSearchCV(
            rf,
            param_grid,
            cv=3,
            scoring='f1',
            n_jobs=1,
            verbose=1
        )
        grid_search.fit(self.X_train, self.y_train)

        self.models['random_forest'] = grid_search.best_estimator_
        print(f"Best params: {grid_search.best_params_}")
        print(f"Best F1 (CV): {grid_search.best_score_:.4f}")

        return self

    def train_neural_network(self):
        """Train a Feedforward Neural Network (MLP) with grid search tuning."""
        print("\n--- Training Neural Network (MLP) ---")

        param_grid = {
            'hidden_layer_sizes': [(64, 32), (128, 64), (128, 64, 32)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001]  # L2 regularization
        }

        mlp = MLPClassifier(
            random_state=42,
            max_iter=300,
            early_stopping=True
        )
        grid_search = GridSearchCV(
            mlp,
            param_grid,
            cv=3,
            scoring='f1',
            n_jobs=1,
            verbose=1
        )
        grid_search.fit(self.X_train, self.y_train)

        self.models['neural_network'] = grid_search.best_estimator_
        print(f"Best params: {grid_search.best_params_}")
        print(f"Best F1 (CV): {grid_search.best_score_:.4f}")

        return self

    def train_all(self):
        """Train all three models in sequence."""
        self.train_logistic_regression()
        self.train_random_forest()
        self.train_neural_network()
        return self

    def get_models(self):
        """Return the dictionary of trained models."""
        return self.models