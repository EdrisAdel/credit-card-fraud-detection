import sys
import os

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_preprocessing import DataPreprocessor
from features import FeatureProcessor
from fraud_models import FraudDetectionModels
from evaluate import ModelEvaluator


def main():
    print("="*50)
    print("Credit Card Fraud Detection Pipeline")
    print("="*50)

    # -------------------------
    # Step 1: Load and preprocess data
    # -------------------------
    preprocessor = DataPreprocessor(filepath="data/raw/creditcard.csv")
    preprocessor.load_data()
    preprocessor.eda()
    preprocessor.preprocess()
    X, y = preprocessor.get_data()

    # -------------------------
    # Step 2: Feature processing — split and SMOTE
    # -------------------------
    feature_processor = FeatureProcessor(X, y, test_size=0.2, random_state=42)
    feature_processor.split()
    feature_processor.apply_smote()
    X_train, X_test, y_train, y_test = feature_processor.get_splits()

    # -------------------------
    # Step 3: Train all models
    # -------------------------
    trainer = FraudDetectionModels(X_train, y_train)
    trainer.train_all()
    models = trainer.get_models()

    # -------------------------
    # Step 4: Evaluate and compare
    # -------------------------
    evaluator = ModelEvaluator(models, X_test, y_test)
    evaluator.evaluate_all()
    evaluator.plot_roc_curves()
    evaluator.plot_precision_recall_curves()
    evaluator.summarize()

    print("\nPipeline complete. All plots saved to reports/")


if __name__ == "__main__":
    main()