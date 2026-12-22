"""Week 4 Capstone: Heart Disease Prediction."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).parent
OUTPUT = BASE / "output"
URL = "https://raw.githubusercontent.com/dataprofessor/data/master/heart-disease-cleveland.csv"
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]


def load_data():
    path = BASE / "data" / "heart.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        pd.read_csv(URL, skipinitialspace=True, na_values="?").to_csv(path, index=False)
    return pd.read_csv(path).drop_duplicates()


def build(model):
    """Imputation, scaling and encoding, followed by the model."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    prepare = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    return Pipeline([("prepare", prepare), ("model", model)])


def main():
    OUTPUT.mkdir(exist_ok=True)
    df = load_data()
    X = df[NUMERIC + CATEGORICAL]
    y = (df["diagnosis"] > 0).astype(int)  # 1 = heart disease
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    search = GridSearchCV(build(SVC()), {"model__C": [0.1, 1, 10],
                                         "model__kernel": ["linear", "rbf"],
                                         "model__gamma": ["scale", 0.1]}, cv=5)
    models = {
        "Logistic Regression": build(LogisticRegression(max_iter=1000)),
        "Decision Tree": build(DecisionTreeClassifier(max_depth=4, random_state=42)),
        "SVM (tuned)": search,
    }
    results, cv_means = {}, {}
    for name, model in models.items():
        # cross-validation uses the training data only
        cv_means[name] = cross_val_score(model, X_train, y_train, cv=5).mean()
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        results[name] = {"cv_accuracy": cv_means[name],
                         "accuracy": accuracy_score(y_test, predicted),
                         "precision": precision_score(y_test, predicted),
                         "recall": recall_score(y_test, predicted)}
    scores = models["Logistic Regression"].decision_function(X_test)
    auc = roc_auc_score(y_test, scores)

    # choose the model by cross-validation, not by test score
    best_name = max(cv_means, key=cv_means.get)
    best = models[best_name]
    print(pd.DataFrame(results).T.round(3).to_string())
    print(f"\nSVM best settings: {search.best_params_}")
    print(f"Selected model: {best_name}")

    ConfusionMatrixDisplay.from_estimator(best, X_test, y_test,
                                          display_labels=["No disease", "Disease"])
    plt.title(best_name)
    plt.tight_layout()
    plt.savefig(OUTPUT / "confusion_matrix.png", dpi=150)
    plt.close()

    axis = plt.figure(figsize=(6, 5)).gca()
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axis, name=name)
    axis.plot([0, 1], [0, 1], "k--")
    plt.tight_layout()
    plt.savefig(OUTPUT / "roc_curve.png", dpi=150)
    plt.close()

    # save, load and predict on new (made-up) data
    joblib.dump(best, OUTPUT / "model.joblib")
    loaded = joblib.load(OUTPUT / "model.joblib")
    patient = pd.DataFrame([{"age": 54, "trestbps": 130, "chol": 240, "thalach": 150,
                             "oldpeak": 1.0, "ca": 0, "sex": 1, "cp": 4, "fbs": 0,
                             "restecg": 0, "exang": 0, "slope": 2, "thal": 3}])
    answer = "likely" if loaded.predict(patient)[0] == 1 else "unlikely"
    print(f"Example patient: heart disease {answer}")

    (OUTPUT / "results.json").write_text(json.dumps(
        {"rows": len(df), "test_rows": len(y_test), "best": best_name,
         "auc_logistic": auc, "models": results}, indent=2))


if __name__ == "__main__":
    main()
