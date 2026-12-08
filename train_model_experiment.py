
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

# Load training and testing data
X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Three feature experiments
experiments = {
    "A - All features": [],
    "B - Without FEV1PRED": ["FEV1PRED"],
    "C - Without FEV1PRED and AGEquartiles": [
        "FEV1PRED",
        "AGEquartiles"
    ]
}

print("\nEXPERIMENT RESULTS\n")

for name, columns_to_remove in experiments.items():

    train_data = X_train.drop(columns=columns_to_remove)
    test_data = X_test.drop(columns=columns_to_remove)

    model = DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    )

    model.fit(train_data, y_train)
    predictions = model.predict(test_data)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    print(name)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("-" * 40)

# Feature importance using all features

model = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance.to_string(index=False))
 