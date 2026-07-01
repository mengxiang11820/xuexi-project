import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(description="Traditional machine learning baseline for data competitions.")
    parser.add_argument("--config", default=None, help="Optional JSON config file.")
    parser.add_argument("--train", default="data/train.csv", help="Path to train csv.")
    parser.add_argument("--test", default="data/test.csv", help="Path to test csv.")
    parser.add_argument("--sample-submission", default=None, help="Optional sample submission csv.")
    parser.add_argument("--target", default=None, help="Target column name.")
    parser.add_argument("--id-column", default=None, help="ID column name.")
    parser.add_argument("--task", choices=["auto", "classification", "regression"], default="auto")
    parser.add_argument("--model", choices=["auto", "extra_trees", "random_forest", "linear"], default="auto")
    parser.add_argument("--output", default="submissions/submission.csv", help="Output submission path.")
    parser.add_argument("--valid-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_config(args):
    values = vars(args).copy()
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
        values.update({k.replace("-", "_"): v for k, v in config.items()})
    return argparse.Namespace(**values)


def read_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def infer_target(train_df, target):
    if target:
        return target

    common_target_names = ["target", "label", "y", "class", "income", "SalePrice"]
    for name in common_target_names:
        if name in train_df.columns:
            return name

    return train_df.columns[-1]


def infer_id_column(train_df, test_df, id_column, target):
    if id_column:
        return id_column

    candidates = ["id", "ID", "Id", "index", "uuid"]
    for name in candidates:
        if name in train_df.columns and name in test_df.columns and name != target:
            return name

    return None


def infer_task(y, task):
    if task != "auto":
        return task

    if pd.api.types.is_numeric_dtype(y):
        unique_count = y.nunique(dropna=True)
        unique_ratio = unique_count / max(len(y), 1)
        if unique_count <= 20 or unique_ratio < 0.05:
            return "classification"
        return "regression"

    return "classification"


def build_preprocessor(x):
    numeric_features = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in x.columns if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def build_model(task, model_name, random_state):
    if model_name == "auto":
        model_name = "extra_trees"

    if task == "classification":
        if model_name == "linear":
            return LogisticRegression(max_iter=2000, n_jobs=-1)
        if model_name == "random_forest":
            return RandomForestClassifier(n_estimators=400, random_state=random_state, n_jobs=-1)
        return ExtraTreesClassifier(n_estimators=500, random_state=random_state, n_jobs=-1)

    if model_name == "linear":
        return Ridge(random_state=random_state)
    if model_name == "random_forest":
        return RandomForestRegressor(n_estimators=400, random_state=random_state, n_jobs=-1)
    return ExtraTreesRegressor(n_estimators=500, random_state=random_state, n_jobs=-1)


def classification_metrics(y_true, y_pred):
    average = "binary" if pd.Series(y_true).nunique(dropna=True) == 2 else "macro"
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average=average),
    }


def regression_metrics(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    return {
        "rmse": rmse,
        "r2": r2_score(y_true, y_pred),
    }


def choose_prediction_column(sample_submission, target, id_column):
    if sample_submission is None:
        return target

    columns = sample_submission.columns.tolist()
    non_id_columns = [col for col in columns if col != id_column]
    if target in non_id_columns:
        return target
    if non_id_columns:
        return non_id_columns[-1]
    return target


def make_submission(test_df, predictions, sample_submission, id_column, prediction_column, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if sample_submission is not None:
        submission = sample_submission.copy()
        if prediction_column not in submission.columns:
            submission[prediction_column] = predictions
        else:
            submission[prediction_column] = predictions
    else:
        submission = pd.DataFrame()
        if id_column and id_column in test_df.columns:
            submission[id_column] = test_df[id_column]
        else:
            submission["id"] = np.arange(len(test_df))
        submission[prediction_column] = predictions

    submission.to_csv(output_path, index=False)
    return output_path


def main():
    args = load_config(parse_args())

    train_df = read_csv(args.train)
    test_df = read_csv(args.test)
    sample_submission = read_csv(args.sample_submission) if args.sample_submission else None

    target = infer_target(train_df, args.target)
    if target not in train_df.columns:
        raise ValueError(f"Target column '{target}' is not in training data.")

    id_column = infer_id_column(train_df, test_df, args.id_column, target)
    task = infer_task(train_df[target], args.task)

    excluded = {target}
    if id_column:
        excluded.add(id_column)

    feature_columns = [col for col in train_df.columns if col not in excluded and col in test_df.columns]
    if not feature_columns:
        raise ValueError("No common feature columns found between train and test data.")

    x = train_df[feature_columns]
    y = train_df[target]
    test_x = test_df[feature_columns]

    stratify = y if task == "classification" and y.nunique(dropna=True) > 1 else None
    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=args.valid_size,
        random_state=args.random_state,
        stratify=stratify,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(x)),
            ("model", build_model(task, args.model, args.random_state)),
        ]
    )

    pipeline.fit(x_train, y_train)
    valid_pred = pipeline.predict(x_valid)

    metrics = classification_metrics(y_valid, valid_pred) if task == "classification" else regression_metrics(y_valid, valid_pred)

    print("Competition baseline finished.")
    print(f"Task: {task}")
    print(f"Target column: {target}")
    print(f"ID column: {id_column if id_column else 'not used'}")
    print(f"Feature count: {len(feature_columns)}")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    pipeline.fit(x, y)
    test_pred = pipeline.predict(test_x)
    prediction_column = choose_prediction_column(sample_submission, target, id_column)
    output_path = make_submission(test_df, test_pred, sample_submission, id_column, prediction_column, args.output)
    print(f"Submission saved to: {output_path}")


if __name__ == "__main__":
    main()


# GitHub account:
# GitHub password/token:
