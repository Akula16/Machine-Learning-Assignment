import argparse
import json
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, ConfusionMatrixDisplay
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FAST_MODE = True
N_ITER = 6 if FAST_MODE else 12
RF_TREES = [100, 200, 300] if FAST_MODE else [180, 300, 450]

IONOSPHERE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data"

def obtain_signal_data(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size == 0:
        urllib.request.urlretrieve(IONOSPHERE_URL, destination)
    frame = pd.read_csv(destination, header=None)
    frame.columns = [f"signal_feature_{index + 1}" for index in range(frame.shape[1] - 1)] + ["signal_class"]
    frame["signal_class"] = frame["signal_class"].map({"g": 1, "b": 0})
    return frame

def engineer_signal_matrix(frame):
    matrix = frame.copy().replace([np.inf, -np.inf], np.nan)
    matrix = matrix.drop_duplicates().reset_index(drop=True)
    labels = matrix.pop("signal_class").astype(int)
    matrix = matrix.apply(pd.to_numeric, errors="coerce")
    matrix = matrix.loc[:, matrix.nunique(dropna=True) > 1]
    return matrix, labels

def assemble_pipeline(algorithm, random_state):
    if algorithm == "Random Forest":
        learner = RandomForestClassifier(random_state=random_state, class_weight="balanced", n_jobs=1)
        search_space = {
            "learner__n_estimators": RF_TREES,
            "learner__max_depth": [None, 5, 8, 12],
            "learner__min_samples_leaf": [1, 2, 3, 5],
            "learner__max_features": ["sqrt", 0.5, 0.8]
        }
    else:
        learner = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            random_state=random_state, n_jobs=1, tree_method="hist"
        )
        search_space = {
            "learner__n_estimators": [120, 220, 320],
            "learner__max_depth": [2, 3, 4, 5],
            "learner__learning_rate": [0.02, 0.04, 0.08],
            "learner__subsample": [0.7, 0.85, 1.0],
            "learner__colsample_bytree": [0.6, 0.8, 1.0],
            "learner__reg_lambda": [1, 4, 8]
        }
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("feature_ranker", SelectKBest(score_func=mutual_info_classif, k=20)),
        ("learner", learner)
    ])
    return pipeline, search_space

def capture_run(model, x_train, x_test, y_train, y_test, algorithm, split, output):
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    predicted = (probability >= 0.5).astype(int)
    summary = {
        "model": algorithm,
        "split": split,
        "accuracy": accuracy_score(y_test, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability)
    }
    fitted_selector = model.named_steps["feature_ranker"]
    chosen_features = x_train.columns[fitted_selector.get_support()].tolist()
    with open(output / f"E_{algorithm.lower().replace(' ', '_')}_{split}_selected_features.json", "w") as handle:
        json.dump(chosen_features, handle, indent=2)
    chart = ConfusionMatrixDisplay(confusion_matrix(y_test, predicted))
    chart.plot()
    plt.title(f"{algorithm} — {split}")
    plt.tight_layout()
    plt.savefig(output / f"E_{algorithm.lower().replace(' ', '_')}_{split}_confusion_matrix.png", dpi=160)
    plt.close()
    with open(output / f"E_{algorithm.lower().replace(' ', '_')}_{split}_classification_report.json", "w") as handle:
        json.dump(classification_report(y_test, predicted, output_dict=True, zero_division=0), handle, indent=2)
    return summary

def conduct_signal_study(source_file, destination, random_state):
    destination.mkdir(parents=True, exist_ok=True)
    source = obtain_signal_data(source_file)
    x, y = engineer_signal_matrix(source)
    source.to_csv(destination / "E_source_dataset.csv", index=False)
    pd.concat([x, y.rename("signal_class")], axis=1).to_csv(destination / "E_prepared_dataset.csv", index=False)
    inventory = {
        "dataset": "UCI Ionosphere",
        "source": IONOSPHERE_URL,
        "records_downloaded": int(len(source)),
        "records_after_duplicate_removal": int(len(x)),
        "feature_count_after_constant_feature_removal": int(x.shape[1]),
        "features": list(x.columns),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "missing_values_by_feature": {k: int(v) for k, v in x.isna().sum().items()},
        "preparation": "Infinite values converted to missing; duplicate rows removed; constant features excluded; median imputation and mutual-information feature selection fitted inside each training fold."
    }
    with open(destination / "E_dataset_inventory.json", "w") as handle:
        json.dump(inventory, handle, indent=2)
    x.describe().to_csv(destination / "E_feature_summary.csv")
    plt.figure(figsize=(10, 4))
    x.std().sort_values(ascending=False).plot(kind="bar")
    plt.ylabel("Standard deviation")
    plt.title("Variation across radar signal features")
    plt.tight_layout()
    plt.savefig(destination / "E_feature_variability.png", dpi=160)
    plt.close()
    plt.figure(figsize=(6, 4))
    y.value_counts().sort_index().plot(kind="bar")
    plt.xticks([0, 1], ["Bad", "Good"], rotation=0)
    plt.ylabel("Records")
    plt.title("Ionosphere class balance")
    plt.tight_layout()
    plt.savefig(destination / "E_class_distribution.png", dpi=160)
    plt.close()
    results = []
    tuning = {}
    for split, test_fraction in [("70_30", 0.30), ("80_20", 0.20)]:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_fraction, stratify=y, random_state=random_state
        )
        for algorithm in ["Random Forest", "XGBoost"]:
            pipeline, search_space = assemble_pipeline(algorithm, random_state)
            search = RandomizedSearchCV(
                pipeline, search_space, n_iter=N_ITER, scoring="roc_auc",
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state),
                random_state=random_state, n_jobs=-1, refit=True
            )
            search.fit(x_train, y_train)
            tuning[f"{split}_{algorithm}"] = {
                "best_cross_validation_roc_auc": float(search.best_score_),
                "best_parameters": search.best_params_
            }
            results.append(capture_run(
                search.best_estimator_, x_train, x_test, y_train, y_test,
                algorithm, split, destination
            ))
    table = pd.DataFrame(results)
    table.to_csv(destination / "E_model_performance.csv", index=False)
    with open(destination / "E_tuning_records.json", "w") as handle:
        json.dump(tuning, handle, indent=2)
    table.set_index(["model", "split"])[["roc_auc", "f1", "balanced_accuracy"]].plot(kind="bar", figsize=(10, 5))
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Radar classification model comparison")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(destination / "E_performance_comparison.png", dpi=160)
    plt.close()
    print(f"Completed. Results saved to: {destination.resolve()}")
    print(table.to_string(index=False))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ionosphere.data")
    parser.add_argument("--output", default="Learner_E_Ionosphere_Study")
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--full", action="store_true", help="use the original, slower search settings")
    args = parser.parse_args()
    global FAST_MODE, N_ITER, RF_TREES
    if args.full:
        FAST_MODE, N_ITER, RF_TREES = False, 12, [180, 300, 450]
    conduct_signal_study(Path(args.input), Path(args.output), args.seed)

if __name__ == "__main__":
    main()
