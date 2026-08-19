"""Model evaluation utilities for the Late Delivery Prediction project."""

from sklearn.metrics import accuracy_score, classification_report


def evaluate_model(model, X, y):
    predictions = model.predict(X)
    return {
        "accuracy": accuracy_score(y, predictions),
        "report": classification_report(y, predictions, output_dict=True),
    }
