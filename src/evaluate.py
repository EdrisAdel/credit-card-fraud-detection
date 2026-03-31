import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for plotting
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)


class ModelEvaluator:
    """Handles evaluation and comparison of trained models"""

    def __init__(self, models, X_test, y_test):
        self.models = models
        self.X_test = X_test
        self.y_test = y_test
        self.results = {}

    def evaluate_all(self):
        """Evaluate all models and store results."""
        for name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"Evaluating: {name.replace('_', ' ').title()}")
            print(f"{'='*50}")

            y_pred = model.predict(self.X_test)
            y_prob = model.predict_proba(self.X_test)[:, 1]

            # Classification report
            print("\n--- Classification Report ---")
            report = classification_report(self.y_test, y_pred)
            print(report)

            # ROC-AUC
            auc = roc_auc_score(self.y_test, y_prob)
            ap = average_precision_score(self.y_test, y_prob)
            print(f"ROC-AUC Score:             {auc:.4f}")
            print(f"Average Precision Score:   {ap:.4f}")

            # Store results
            self.results[name] = {
                'y_pred': y_pred,
                'y_prob': y_prob,
                'auc': auc,
                'average_precision': ap,
                'report': report
            }

            # Confusion matrix plot
            self._plot_confusion_matrix(name, y_pred)

        return self

    def _plot_confusion_matrix(self, name, y_pred):
        """Plot and save confusion matrix for a given model."""
        cm = confusion_matrix(self.y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Legitimate', 'Fraud'],
            yticklabels=['Legitimate', 'Fraud']
        )
        plt.title(f"Confusion Matrix: {name.replace('_', ' ').title()}")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        filename = f"reports/confusion_matrix_{name}.png"
        plt.savefig(filename)
        plt.show()
        print(f"Saved: {filename}")

    def plot_roc_curves(self):
        """Plot ROC curves for all models on one chart."""
        plt.figure(figsize=(8, 6))

        for name, result in self.results.items():
            fpr, tpr, _ = roc_curve(self.y_test, result['y_prob'])
            plt.plot(
                fpr, tpr,
                label=f"{name.replace('_', ' ').title()} (AUC = {result['auc']:.4f})"
            )

        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves: Model Comparison")
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig("reports/roc_curves.png")
        plt.show()
        print("Saved: reports/roc_curves.png")

        return self

    def plot_precision_recall_curves(self):
        """Plot Precision-Recall curves for all models on one chart."""
        plt.figure(figsize=(8, 6))

        for name, result in self.results.items():
            precision, recall, _ = precision_recall_curve(
                self.y_test, result['y_prob']
            )
            plt.plot(
                recall, precision,
                label=f"{name.replace('_', ' ').title()} (AP = {result['average_precision']:.4f})"
            )

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curves: Model Comparison")
        plt.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig("reports/precision_recall_curves.png")
        plt.show()
        print("Saved: reports/precision_recall_curves.png")

        return self

    def summarize(self):
        """Print a final comparison table of all models."""
        print("\n" + "="*50)
        print("FINAL MODEL COMPARISON SUMMARY")
        print("="*50)
        print(f"{'Model':<25} {'ROC-AUC':>10} {'Avg Precision':>15}")
        print("-"*50)
        for name, result in self.results.items():
            print(
                f"{name.replace('_', ' ').title():<25}"
                f"{result['auc']:>10.4f}"
                f"{result['average_precision']:>15.4f}"
            )
        print("="*50)

        best = max(self.results, key=lambda x: self.results[x]['auc'])
        print(f"\nBest model by ROC-AUC: {best.replace('_', ' ').title()}")

        return self