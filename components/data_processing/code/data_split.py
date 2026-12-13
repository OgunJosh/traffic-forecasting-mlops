import argparse
import logging
from pathlib import Path
import mltable
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

def save_as_mltable(df, out_dir):
    """Save DataFrame as MLTable using MLTable API."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Ensure DateTime is not index
    if df.index.name == 'DateTime' or 'DateTime' in df.index.names:
        df = df.reset_index()
    
    logger.info("Columns to be saved: %s", df.columns.tolist())
    logger.info("Data types: %s", df.dtypes.to_dict())
    
    # Save parquet first
    data_path = out_dir / "data.parquet"
    df.to_parquet(data_path, index=False)
    logger.info("Writing %d rows to %s", len(df), data_path)
    
    # Create MLTable using the from_parquet_files method
    tbl = mltable.from_parquet_files(paths=[{'file': str(data_path)}])
    tbl.save(str(out_dir))
    
    logger.info("Saved MLTable to %s", out_dir)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_data", type=str)
    parser.add_argument("--train_output", type=str)
    parser.add_argument("--test_output", type=str)
    args = parser.parse_args()
    logger.info("--------------------------------")

    logger.info(" ".join(f"{k}={v}" for k, v in vars(args).items()))
    logger.info(f"\ninput data: {args.input_data}")
    logger.info(f"train output: {args.train_output}")
    logger.info(f"test output: {args.test_output}")
    logger.info("--------------------------------")

    logger.info("Loading input MLTable from %s", args.input_data)
    tbl = mltable.load(args.input_data)
    df = tbl.to_pandas_dataframe()
    logger.info("Loaded %d rows", len(df))
    logger.info(f"Columns: {df.columns.tolist()}")

    required_cols = ["DateTime", "Junction", "Vehicles"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("All required columns present.")

    # Ensure DateTime is datetime type and sorted
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    df = df.sort_values(["Junction", "DateTime"]).reset_index(drop=True)
    
    # DEBUG: Show junction coverage
    logger.info("\n=== Junction Coverage ===")
    coverage = df.groupby('Junction')['DateTime'].agg(['count', 'nunique', 'min', 'max']).round(0)
    logger.info("Junction\tRows\tUnique Times\tStart\t\tEnd")
    for junction in sorted(df['Junction'].unique()):
        row = coverage.loc[junction]
        logger.info("%s\t%d\t%d\t\t%s\t%s", 
                   junction, row['count'], row['nunique'], 
                   row['min'].strftime('%Y-%m-%d'), row['max'].strftime('%Y-%m-%d'))

    # ✅ FIXED 80/20 SPLIT - No data loss, no TimeSeriesSplit complexity
    train_dfs = []
    test_dfs = []
    TRAIN_RATIO = 0.8
    
    for junction in sorted(df['Junction'].unique()):
        logger.info(f"\n=== Processing {junction} ===")
        
        junction_df = df[df['Junction'] == junction].sort_values('DateTime')
        junction_times = sorted(junction_df['DateTime'].unique())
        n_times = len(junction_times)
        
        logger.info(f"  {junction}: {n_times} timestamps ({junction_times[0]} to {junction_times[-1]})")
        
        # 80/20 split on timestamps (chronological)
        split_point = int(n_times * TRAIN_RATIO)
        train_times = junction_times[:split_point]
        test_times = junction_times[split_point:]
        
        train_df_j = junction_df[junction_df['DateTime'].isin(train_times)].reset_index(drop=True)
        test_df_j = junction_df[junction_df['DateTime'].isin(test_times)].reset_index(drop=True)
        
        train_dfs.append(train_df_j)
        test_dfs.append(test_df_j)
        
        train_pct = len(train_df_j) / len(junction_df) * 100
        test_pct = len(test_df_j) / len(junction_df) * 100
        logger.info(f"  80/20 split: train={len(train_df_j)} rows ({train_pct:.1f}%, {train_df_j['DateTime'].min()} to {train_df_j['DateTime'].max()}), test={len(test_df_j)} rows ({test_pct:.1f}%, {test_df_j['DateTime'].min()} to {test_df_j['DateTime'].max()})")
    
    # Combine across all junctions
    train_df = pd.concat(train_dfs, ignore_index=True).sort_values(['Junction', 'DateTime'])
    test_df = pd.concat(test_dfs, ignore_index=True).sort_values(['Junction', 'DateTime'])
    
    logger.info(f"\n=== FINAL SUMMARY ===")
    total_rows = len(train_df) + len(test_df)
    train_pct = len(train_df) / total_rows * 100
    test_pct = len(test_df) / total_rows * 100
    logger.info("FINAL: train=%d rows (%.1f%%), test=%d rows (%.1f%%), total=%d rows", 
                len(train_df), train_pct, len(test_df), test_pct, total_rows)
    logger.info("Train junctions: %s", sorted(train_df['Junction'].unique()))
    logger.info("Test junctions: %s", sorted(test_df['Junction'].unique()))
    logger.info("Overall time range - Train: %s to %s", train_df["DateTime"].min(), train_df["DateTime"].max())
    logger.info("                 Test:  %s to %s", test_df["DateTime"].min(), test_df["DateTime"].max())

    save_as_mltable(train_df, args.train_output)
    save_as_mltable(test_df, args.test_output)

if __name__ == "__main__":
    main()
