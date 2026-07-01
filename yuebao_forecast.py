from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error


DATA_DIR = Path("data")
OUTPUT_DIR = Path("submissions")
RANDOM_STATE = 42

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def load_data():
    balance = pd.read_csv(DATA_DIR / "user_balance_table.csv")
    interest = pd.read_csv(DATA_DIR / "mfd_day_share_interest.csv")
    shibor = pd.read_csv(DATA_DIR / "mfd_bank_shibor.csv")

    balance["report_date"] = pd.to_datetime(balance["report_date"].astype(str), format="%Y%m%d")
    interest["date"] = pd.to_datetime(interest["mfd_date"].astype(str), format="%Y%m%d")
    shibor["date"] = pd.to_datetime(shibor["mfd_date"].astype(str), format="%Y%m%d")

    return balance, interest, shibor


def aggregate_daily(balance):
    fill_zero_columns = [
        "total_purchase_amt",
        "direct_purchase_amt",
        "purchase_bal_amt",
        "purchase_bank_amt",
        "total_redeem_amt",
        "consume_amt",
        "transfer_amt",
        "tftobal_amt",
        "tftocard_amt",
        "share_amt",
        "category1",
        "category2",
        "category3",
        "category4",
        "tBalance",
        "yBalance",
    ]
    balance[fill_zero_columns] = balance[fill_zero_columns].fillna(0)

    daily = balance.groupby("report_date", as_index=False).agg(
        purchase=("total_purchase_amt", "sum"),
        redeem=("total_redeem_amt", "sum"),
        tBalance=("tBalance", "sum"),
        yBalance=("yBalance", "sum"),
        direct_purchase_amt=("direct_purchase_amt", "sum"),
        purchase_bal_amt=("purchase_bal_amt", "sum"),
        purchase_bank_amt=("purchase_bank_amt", "sum"),
        consume_amt=("consume_amt", "sum"),
        transfer_amt=("transfer_amt", "sum"),
        tftobal_amt=("tftobal_amt", "sum"),
        tftocard_amt=("tftocard_amt", "sum"),
        share_amt=("share_amt", "sum"),
        category1=("category1", "sum"),
        category2=("category2", "sum"),
        category3=("category3", "sum"),
        category4=("category4", "sum"),
        active_users=("user_id", "nunique"),
        records=("user_id", "count"),
    )
    return daily.rename(columns={"report_date": "date"}).sort_values("date").reset_index(drop=True)


def build_calendar(start_date, end_date):
    calendar = pd.DataFrame({"date": pd.date_range(start_date, end_date, freq="D")})
    calendar["day"] = calendar["date"].dt.day
    calendar["month"] = calendar["date"].dt.month
    calendar["dayofweek"] = calendar["date"].dt.dayofweek
    calendar["is_weekend"] = calendar["dayofweek"].isin([5, 6]).astype(int)
    calendar["is_month_start"] = calendar["date"].dt.is_month_start.astype(int)
    calendar["is_month_end"] = calendar["date"].dt.is_month_end.astype(int)
    calendar["weekofyear"] = calendar["date"].dt.isocalendar().week.astype(int)
    return calendar


def add_time_features(df, target_columns):
    df = df.sort_values("date").reset_index(drop=True)
    lag_days = [1, 2, 3, 7, 14, 21, 28]
    windows = [3, 7, 14, 21, 30]

    for target in target_columns:
        for lag in lag_days:
            df[f"{target}_lag_{lag}"] = df[target].shift(lag)

        shifted = df[target].shift(1)
        for window in windows:
            df[f"{target}_rolling_mean_{window}"] = shifted.rolling(window).mean()
            df[f"{target}_rolling_std_{window}"] = shifted.rolling(window).std()
            df[f"{target}_rolling_min_{window}"] = shifted.rolling(window).min()
            df[f"{target}_rolling_max_{window}"] = shifted.rolling(window).max()

        df[f"{target}_diff_1"] = df[target].shift(1) - df[target].shift(2)
        df[f"{target}_diff_7"] = df[target].shift(7) - df[target].shift(14)

    return df


def prepare_features(daily, interest, shibor):
    start_date = daily["date"].min()
    end_date = pd.Timestamp("2014-09-30")
    df = build_calendar(start_date, end_date)
    df = df.merge(daily, on="date", how="left")
    df = df.merge(interest.drop(columns=["mfd_date"]), on="date", how="left")
    df = df.merge(shibor.drop(columns=["mfd_date"]), on="date", how="left")

    amount_columns = [
        "purchase",
        "redeem",
        "tBalance",
        "yBalance",
        "direct_purchase_amt",
        "purchase_bal_amt",
        "purchase_bank_amt",
        "consume_amt",
        "transfer_amt",
        "tftobal_amt",
        "tftocard_amt",
        "share_amt",
        "category1",
        "category2",
        "category3",
        "category4",
        "active_users",
        "records",
    ]
    df[amount_columns] = df[amount_columns].fillna(0)
    df = add_time_features(df, amount_columns)
    df = df.ffill().bfill()
    return df


def feature_columns(df):
    excluded = {"date", "purchase", "redeem"}
    return [col for col in df.columns if col not in excluded]


def train_one_target(train_df, features, target):
    x = train_df[features]
    y = train_df[target]

    model = ExtraTreesRegressor(
        n_estimators=260,
        max_features=0.8,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(x, y)
    return model


def evaluate_backtest(df, features):
    train_df = df[df["date"] <= "2014-08-31"].copy()
    train_df = train_df[train_df["date"] >= "2013-08-01"].copy()

    fold_train = train_df[train_df["date"] <= "2014-07-31"].copy()
    fold_valid = train_df[(train_df["date"] >= "2014-08-01") & (train_df["date"] <= "2014-08-31")].copy()

    purchase_model = train_one_target(fold_train, features, "purchase")
    redeem_model = train_one_target(fold_train, features, "redeem")

    purchase_pred = np.maximum(purchase_model.predict(fold_valid[features]), 0)
    redeem_pred = np.maximum(redeem_model.predict(fold_valid[features]), 0)

    return pd.DataFrame(
        [
            {
                "valid_start": fold_valid["date"].min().strftime("%Y-%m-%d"),
                "valid_end": fold_valid["date"].max().strftime("%Y-%m-%d"),
                "purchase_mape": mean_absolute_percentage_error(fold_valid["purchase"], purchase_pred),
                "redeem_mape": mean_absolute_percentage_error(fold_valid["redeem"], redeem_pred),
                "purchase_rmse": mean_squared_error(fold_valid["purchase"], purchase_pred, squared=False),
                "redeem_rmse": mean_squared_error(fold_valid["redeem"], redeem_pred, squared=False),
            }
        ]
    )


def predict_september(df, features):
    # September has no real transaction fields. A direct tree prediction can be
    # dragged down by unknown fields filled with 0, so the final submission uses
    # a robust seasonal baseline based only on known historical target values.
    history = df[(df["date"] <= "2014-08-31") & (df["purchase"] > 0)].copy()
    history["dayofweek"] = history["date"].dt.dayofweek

    rows = []
    for current_date in pd.date_range("2014-09-01", "2014-09-30", freq="D"):
        recent_mean = history.tail(30)[["purchase", "redeem"]].mean()
        same_weekday_mean = history[history["dayofweek"] == current_date.dayofweek].tail(4)[["purchase", "redeem"]].mean()
        pred = 0.5 * recent_mean + 0.5 * same_weekday_mean
        rows.append(
            {
                "date": current_date,
                "purchase": pred["purchase"],
                "redeem": pred["redeem"],
            }
        )

    result = pd.DataFrame(rows)
    result["report_date"] = result["date"].dt.strftime("%Y%m%d").astype(int)
    result["purchase"] = result["purchase"].round().astype(int)
    result["redeem"] = result["redeem"].round().astype(int)
    return result[["report_date", "purchase", "redeem"]]


def save_submission(submission):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "tc_comp_predict_table.csv"
    submission.to_csv(output_path, index=False, header=False)
    return output_path


def main():
    balance, interest, shibor = load_data()
    daily = aggregate_daily(balance)
    df = prepare_features(daily, interest, shibor)
    features = feature_columns(df)

    backtest = evaluate_backtest(df, features)
    print("Backtest result:")
    print(backtest.to_string(index=False))
    print()
    print("Purchase MAPE: {:.6f}".format(backtest["purchase_mape"].mean()))
    print("Redeem MAPE: {:.6f}".format(backtest["redeem_mape"].mean()))

    submission = predict_september(df, features)
    output_path = save_submission(submission)

    print()
    print("September prediction:")
    print(submission.to_string(index=False))
    print()
    print(f"Submission saved to: {output_path}")


if __name__ == "__main__":
    main()


# GitHub account:
# GitHub password/token:
