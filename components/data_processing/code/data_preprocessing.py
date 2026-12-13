import argparse
import logging
from pathlib import Path
import mltable
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def create_features(df):
    df = df.copy()
    # assumes DateTime is the index
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["quarter"] = df.index.quarter
    df["month"] = df.index.month
    df["year"] = df.index.year
    df["dayofyear"] = df.index.dayofyear
    df["dayofmonth"] = df.index.day
    df["weekofyear"] = df.index.isocalendar().week
    return df


def add_lags(df, target_col="Vehicles", lags=(24, 48, 72)):
    df = df.copy()
    target_map = df[target_col].to_dict()
    for h in lags:
        col = f"lag_{h}h"
        df[col] = (df.index - pd.Timedelta(f"{h} hours")).map(target_map)
    return df


def remove_outliers_iqr(df, target_col="Vehicles", iqr_factor=1.5):
    """Simple per-junction IQR filter."""
    def _f(group):
        q1 = group[target_col].quantile(0.25)
        q3 = group[target_col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr
        return group[(group[target_col] >= lower) & (group[target_col] <= upper)]

    before = len(df)
    df_filtered = pd.concat([
        _f(group) for _, group in df.groupby("Junction")
    ])
    logger.info(f"Unique junctions after outlier removal: {df_filtered['Junction'].unique()}")
    after = len(df_filtered)
    logger.info("Outlier removal: %d -> %d rows", before, after)
    return df_filtered



def save_as_mltable(df, out_dir: str):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "data.parquet"
    logger.info("Writing %d rows to %s", len(df), data_path)
    df.to_parquet(data_path, index=False)
    
    mltable_content = """type: mltable
paths:
  - file: ./data.parquet
transformations:
  - read_parquet:
      include_path_column: false
"""
    (out_dir / "MLTable").write_text(mltable_content)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data", type=str)
    parser.add_argument("--output_data", type=str)

    args = parser.parse_args()
    logger.info("--------------------------------")

    logger.info(" ".join(f"{k}={v}" for k, v in vars(args).items()))

    logger.info(f"\ninput data: {args.input_data}")
    logger.info(f"output folder: {args.output_data}")
    logger.info("--------------------------------")

    logger.info("Loading input MLTable from %s", args.input_data)
    tbl = mltable.load(args.input_data)
    df = tbl.to_pandas_dataframe()
    logger.info(f"Loaded {len(df)} rows with columns: {df.columns.tolist()}")

    required_cols = ["DateTime", "Junction", "Vehicles"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("All required columns present.")

    dtypes = df.dtypes.to_dict()
    logger.info("Initial data types: %s", dtypes)
    logger.info(f"Initial shape of data: {df.shape}")

    # basic cleaning and typing
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    df = df.sort_values(["Junction", "DateTime"]).reset_index(drop=True)

    # set index to DateTime for feature / lag creation
    df = df.set_index("DateTime")

    # outlier removal
    df = remove_outliers_iqr(df, target_col="Vehicles")

    # feature creation and lags, per junction
    logger.info("Creating time features and lags")
    df = (
        df.groupby("Junction", group_keys=False)
          .apply(create_features)
    )
    df = (
        df.groupby("Junction", group_keys=False)
          .apply(add_lags, target_col="Vehicles", lags=(24, 48, 72))
    )
    logger.info("Created features and lags: %s", [col for col in df.columns if col.startswith("lag_")])

    logger.info(f"Final shape of pre-processed data: {df.shape}")
    df_to_save = df.reset_index()
    logger.info(f"Columns to be saved: {df_to_save.columns.tolist()}")
    save_as_mltable(df_to_save, args.output_data)



if __name__ == "__main__":
    main()
