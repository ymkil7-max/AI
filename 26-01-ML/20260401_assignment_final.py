# -*- coding: utf-8 -*-
"""
 2026.04.01 MachineLearningProgramming Assignment_final
 number : 2026254016
 name   : Kil YoungMin
Subject: Determines whether there is a delay using flight time and operation information. (Classification)

Required Package :
pip install pandas numpy scikit-learn openml matplotlib seaborn
"""
import warnings
warnings.filterwarnings("ignore") # Ignore warning messages for clean output

import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# -------------------------------------------------
# Logging Function
# -------------------------------------------------
def log(msg):
    print(f"{datetime.now().strftime('%Y%m%d%H%M%S')}: {msg}")


# -------------------------------------------------
# Load Data (Local cache priority)
# -------------------------------------------------
def load_airlines_openml_cached(sample_size=100_000, random_state=42):
    base_dir = Path("./airlines_data")
    base_dir.mkdir(exist_ok=True)

    raw_path = base_dir / "airlines_raw.csv"
    # Restrict network usage and cache locally to improve speed.
    if raw_path.exists():
        log("Loading raw dataset from local CSV")
        df = pd.read_csv(raw_path)
    else:
        log("Downloading dataset from OpenML")
        bunch = fetch_openml(data_id=1169, as_frame=True)
        df = bunch.frame.copy()
        df.columns = [str(c).strip() for c in df.columns]
        df.to_csv(raw_path, index=False, encoding="utf-8-sig")
        log(f"Saved RAW dataset to: {raw_path}")

    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
        log(f"Sampled dataset size: {df.shape}")

    return df


# -------------------------------------------------
# Save actual field information
# -------------------------------------------------
def save_field_info(df):
    base_dir = Path("./airlines_data")
    field_info_path = base_dir / "airlines_field_info.csv"

    field_info = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "non_null_count": df.notna().sum().values,
        "null_count": df.isna().sum().values,
        "n_unique": df.nunique(dropna=True).values,
        "sample_value": [
            df[c].dropna().iloc[0] if df[c].dropna().shape[0] > 0 else None
            for c in df.columns
        ]
    })

    field_info.to_csv(field_info_path, index=False, encoding="utf-8-sig")
    log(f"Saved FIELD INFO to: {field_info_path}")


# -------------------------------------------------
# Create or convert features
# -------------------------------------------------
def create_features(df, use_time_sincos=False):
    data = df.copy()

    y = data["Delay"].astype(int)
    X = data.drop(columns=["Delay"])

    # Derived variable regarding weekend status
    X["is_weekend"] = X["DayOfWeek"].isin([6, 7]).astype(int)

    # Departure time preprocessing: Time -> sin/cos
    if use_time_sincos:
        X["time_sin"] = np.sin(2 * np.pi * X["Time"] / 1440)
        X["time_cos"] = np.cos(2 * np.pi * X["Time"] / 1440)
        X = X.drop(columns=["Time"])

    return X, y

# -------------------------------------------------
# Save dataset to be processed
# -------------------------------------------------
def save_processed_dataset(X, y, filename):
    base_dir = Path("./airlines_data")
    processed = X.copy()
    processed["Delay"] = y
    out_path = base_dir / filename
    processed.to_csv(out_path, index=False, encoding="utf-8-sig")
    log(f"Saved PROCESSED dataset to: {out_path}")


# -------------------------------------------------
# save train/test
# -------------------------------------------------
def save_train_test(X_train, X_test, y_train, y_test, prefix):
    base_dir = Path("./airlines_data")

    X_train.to_csv(base_dir / f"{prefix}_X_train.csv", index=False, encoding="utf-8-sig")
    X_test.to_csv(base_dir / f"{prefix}_X_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"Delay": y_train}).to_csv(base_dir / f"{prefix}_y_train.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"Delay": y_test}).to_csv(base_dir / f"{prefix}_y_test.csv", index=False, encoding="utf-8-sig")

    log(f"Saved TRAIN/TEST datasets for: {prefix}")


# -------------------------------------------------
# 5. create preprocessor
#    mode='minimal' : Simply converting categorical types to numbers
#    mode='full'    : Existing preprocessing (missing values + scaling + one-hot)
# -------------------------------------------------
def build_preprocessor(X_train, mode="full"):
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    log(f"build_preprocessor mode={mode}")
    log(f"numeric_cols={len(numeric_cols)}, categorical_cols={len(categorical_cols)}")

    if mode == "minimal":
        # Almost no preprocessing
        numeric_pipeline = "passthrough"
        # for missing categorical values, treat them as the most frequency
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")), #
            ("ordinal", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ))
        ])

    elif mode == "full":
        """
        For missing numerical values, treat them as the median; 
        for       categorical values, treat them as the most frequency
        """
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
    else:
        raise ValueError("mode must be 'minimal' or 'full'")

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    return preprocessor, numeric_cols, categorical_cols


# -------------------------------------------------
# model evaluation function
# -------------------------------------------------
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_end = time.perf_counter()
    train_time = fit_end - fit_start

    pred_train_start = time.perf_counter()
    pred_train = model.predict(X_train)
    pred_train_end = time.perf_counter()
    train_predict_time = pred_train_end - pred_train_start

    pred_test_start = time.perf_counter()
    pred_test = model.predict(X_test)
    pred_test_end = time.perf_counter()
    test_predict_time = pred_test_end - pred_test_start

    train_acc = accuracy_score(y_train, pred_train)
    test_acc = accuracy_score(y_test, pred_test)
    precision = precision_score(y_test, pred_test, zero_division=0)
    recall = recall_score(y_test, pred_test, zero_division=0)
    f1 = f1_score(y_test, pred_test, zero_division=0)
    cm = confusion_matrix(y_test, pred_test)

    log(f"===== {name} =====")
    log(f"Train Accuracy    : {train_acc:.4f}")
    log(f"Test Accuracy     : {test_acc:.4f}")
    log(f"Precision         : {precision:.4f}")
    log(f"Recall            : {recall:.4f}")
    log(f"F1-score          : {f1:.4f}")
    log(f"Training Time (s) : {train_time:.4f}")
    log(f"Train Predict (s) : {train_predict_time:.4f}")
    log(f"Test Predict (s)  : {test_predict_time:.4f}")
    log("Classification Report")
    print(classification_report(y_test, pred_test, digits=4, zero_division=0))

    return {
        "name": name,
        "model": model,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "train_time": train_time,
        "train_predict_time": train_predict_time,
        "test_predict_time": test_predict_time,
        "confusion_matrix": cm
    }


# -------------------------------------------------
# confusion matrix visualization
# -------------------------------------------------
def plot_confusion_matrix(cm, title):
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()


# -------------------------------------------------
# RandomForest Feature Importance
# -------------------------------------------------
def plot_rf_feature_importance(fitted_pipeline, title, top_n=20):
    preprocessor = fitted_pipeline.named_steps["prep"]
    rf_model = fitted_pipeline.named_steps["clf"]

    feature_names = preprocessor.get_feature_names_out()
    importances = rf_model.feature_importances_

    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=fi, x="importance", y="feature")
    plt.title(title)
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()

    return fi


# -------------------------------------------------
# Logistic Feature Importance
# Logistic uses coef_ because it has no feature_importances_
# -------------------------------------------------
def plot_logistic_feature_importance(fitted_pipeline, title, top_n=20, absolute=True):
    preprocessor = fitted_pipeline.named_steps["prep"]
    logistic_model = fitted_pipeline.named_steps["clf"]

    feature_names = preprocessor.get_feature_names_out()
    coefficients = logistic_model.coef_.ravel()

    fi = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients)
    })

    if absolute:
        fi = fi.sort_values("abs_coefficient", ascending=False).head(top_n)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=fi, x="abs_coefficient", y="feature")
        plt.title(title)
        plt.xlabel("Absolute Coefficient")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.show()
    else:
        fi = fi.sort_values("coefficient", ascending=False).head(top_n)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=fi, x="coefficient", y="feature")
        plt.title(title)
        plt.xlabel("Coefficient")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.show()

    return fi


# -------------------------------------------------
# Run experiment once
# -------------------------------------------------
def run_experiment(
    df,
    name,
    model_type="logistic",
    use_time_sincos=False,
    preprocess_mode="full",
    random_state=42
):
    log(f"Starting experiment: {name}")

    X, y = create_features(df, use_time_sincos=use_time_sincos)

    processed_filename = f"{name.lower().replace(' ', '_')}_processed.csv"
    save_processed_dataset(X, y, processed_filename)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=random_state,
        stratify=y
    )

    save_train_test(
        X_train, X_test, y_train, y_test,
        prefix=name.lower().replace(" ", "_")
    )

    preprocessor, numeric_cols, categorical_cols = build_preprocessor(
        X_train,
        mode=preprocess_mode
    )

    if model_type == "logistic":
        if preprocess_mode == "minimal":
            model = Pipeline([
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
            ])
        else :
            model = Pipeline([
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))
            ])

        result = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        return result

    elif model_type == "random_forest":
        base_pipeline = Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(
                random_state=random_state,
                class_weight="balanced",
                n_jobs=-1
            ))
        ])

        param_grid = {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [10, 20, None],
            "clf__min_samples_split": [2, 10]
        }

        grid = GridSearchCV(
            base_pipeline,
            param_grid=param_grid,
            cv=3,
            scoring="f1",
            n_jobs=-1,
            verbose=1
        )

        grid_start = time.perf_counter()
        grid.fit(X_train, y_train)
        grid_end = time.perf_counter()
        grid_search_time = grid_end - grid_start

        log(f"[{name}] Best Params: {grid.best_params_}")
        log(f"[{name}] GridSearch Time (s): {grid_search_time:.4f}")

        best_model = grid.best_estimator_
        result = evaluate_model(name, best_model, X_train, X_test, y_train, y_test)
        result["grid_search_time"] = grid_search_time
        result["best_params"] = grid.best_params_
        return result

    else:
        raise ValueError("model_type must be 'logistic' or 'random_forest'")


# -------------------------------------------------
# main module
# -------------------------------------------------
def main():
    log("Program start")

    # 1. load data
    df = load_airlines_openml_cached(sample_size=100_000, random_state=42)

    log("Data basic info")
    log(f"shape: {df.shape}")
    print(df.head())

    # 2. save field info
    save_field_info(df)

    results = []

    # 3-1. Logistic : Minimal preprocessing
    res_logistic = run_experiment(
        df=df,
        name="Logistic",
        model_type="logistic",
        use_time_sincos=False,
        preprocess_mode="minimal"
    )
    results.append(res_logistic)
    plot_confusion_matrix(res_logistic["confusion_matrix"], "Logistic")

    # 3-2. Logistic + sin/cos : full preprocessing
    res_logistic_sc = run_experiment(
        df=df,
        name="Logistic with sincos",
        model_type="logistic",
        use_time_sincos=True,
        preprocess_mode="full"
    )
    results.append(res_logistic_sc)
    plot_confusion_matrix(res_logistic_sc["confusion_matrix"], "Logistic with sin/cos")

    # 3-3. RandomForest : Minimal preprocessing
    res_rf = run_experiment(
        df=df,
        name="RandomForest",
        model_type="random_forest",
        use_time_sincos=False,
        preprocess_mode="minimal"
    )
    results.append(res_rf)
    plot_confusion_matrix(res_rf["confusion_matrix"], "RandomForest")

    # 3-4. RandomForest + sin/cos : full preprocessing
    res_rf_sc = run_experiment(
        df=df,
        name="RandomForest with sincos",
        model_type="random_forest",
        use_time_sincos=True,
        preprocess_mode="full"
    )
    results.append(res_rf_sc)
    plot_confusion_matrix(res_rf_sc["confusion_matrix"], "RandomForest with sin/cos")

    # 4. Performance comparison table
    comparison_rows = []
    for r in results:
        comparison_rows.append({
            "Model": r["name"],
            "Accuracy": r["test_acc"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1"],
            "Train Time (s)": r["train_time"],
            "Train Predict (s)": r["train_predict_time"],
            "Test Predict (s)": r["test_predict_time"],
            "GridSearch Time (s)": r.get("grid_search_time", np.nan)
        })

    comparison = pd.DataFrame(comparison_rows)
    comparison_path = Path("./airlines_data") / "model_comparison_4models.csv"
    comparison.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    log("===== Performance comparison of 4 models =====")
    print(comparison.round(4))
    log(f"Saved model comparison to: {comparison_path}")

    # 5. Logistic Feature Importance
    fi_logistic_min = plot_logistic_feature_importance(
        res_logistic["model"],
        "Logistic Feature Importance (Minimal Preprocessing, Top 20)",
        top_n=20,
        absolute=True
    )
    fi_logistic_sc = plot_logistic_feature_importance(
        res_logistic_sc["model"],
        "Logistic with sin/cos Feature Importance (Full Preprocessing, Top 20)",
        top_n=20,
        absolute=True
    )

    fi_logistic_min.to_csv(
        Path("./airlines_data") / "logistic_feature_importance_minimal.csv",
        index=False,
        encoding="utf-8-sig"
    )
    fi_logistic_sc.to_csv(
        Path("./airlines_data") / "logistic_feature_importance_sincos.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 6. RandomForest Feature Importance
    fi_rf_min = plot_rf_feature_importance(
        res_rf["model"],
        "RandomForest Feature Importance (Minimal Preprocessing, Top 20)",
        top_n=20
    )
    fi_rf_sc = plot_rf_feature_importance(
        res_rf_sc["model"],
        "RandomForest with sin/cos Feature Importance (Full Preprocessing, Top 20)",
        top_n=20
    )

    fi_rf_min.to_csv(
        Path("./airlines_data") / "rf_feature_importance_minimal.csv",
        index=False,
        encoding="utf-8-sig"
    )
    fi_rf_sc.to_csv(
        Path("./airlines_data") / "rf_feature_importance_sincos.csv",
        index=False,
        encoding="utf-8-sig"
    )

    log("Saved feature importance CSV files")
    log("Program end")


if __name__ == "__main__":
    main()