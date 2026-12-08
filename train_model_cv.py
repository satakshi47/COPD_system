
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# 1. Load original dataset
df = pd.read_csv("data/dataset.csv")

# 2. Remove unwanted columns
df = df.drop(
    columns=["Unnamed: 0", "ID", "copd", "HAD", "IHD"]
)

# 3. Separate features and target
X = df.drop(columns=["COPDSEVERITY"])
y = df["COPDSEVERITY"]

# 4. Create stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Define four ML models
models = {
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    ),

    "Decision Tree": make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        )
    ),

    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )
    ),

    "SVM": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(class_weight="balanced")
    )
}

# 6. Define 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 7. Evaluate models
print("\n5-FOLD CROSS-VALIDATION RESULTS")
print("=" * 55)

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "f1_macro"]
    )

    accuracy_scores = scores["test_accuracy"]
    f1_scores = scores["test_f1_macro"]

    print(f"\nModel: {name}")

    print("Fold Accuracies:",
          [round(x, 4) for x in accuracy_scores])

    print("Mean Accuracy:",
          round(accuracy_scores.mean(), 4))

    print("Accuracy Std:",
          round(accuracy_scores.std(), 4))

    print("Mean Macro F1:",
          round(f1_scores.mean(), 4))

    print("-" * 55)

print("\nCross-validation completed!")
