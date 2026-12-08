
import pandas as pd
import joblib

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score
)

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Load trained Decision Tree
model = joblib.load("models/decision_tree.joblib")

# Predict
predictions = model.predict(X_test)

# Evaluation
print("\nFINAL TEST SET EVALUATION")
print("=" * 45)

print("Accuracy:", accuracy_score(y_test, predictions))

print("Macro F1:", f1_score(
    y_test, predictions, average="macro"
))

print("\nClassification Report:")
print(classification_report(
    y_test, predictions, zero_division=0
))

print("\nConfusion Matrix:")

labels = ["MILD", "MODERATE", "SEVERE", "VERY SEVERE"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print(pd.DataFrame(
    cm,
    index=labels,
    columns=labels
))
