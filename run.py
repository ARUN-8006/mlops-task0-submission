import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> None:
    logging.basicConfig(
        filename=log_file,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def write_metrics(path: str, metrics: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_config(config_path: str) -> Dict[str, Any]:
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML config: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure: config must be a YAML mapping/object")

    required = ["seed", "window", "version"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing config field(s): {', '.join(missing)}")

    if not isinstance(config["seed"], int):
        raise ValueError("Invalid config: seed must be an integer")

    if not isinstance(config["window"], int) or config["window"] <= 0:
        raise ValueError("Invalid config: window must be a positive integer")

    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError("Invalid config: version must be a non-empty string")

    np.random.seed(config["seed"])
    return config


def load_dataset(input_path: str) -> pd.DataFrame:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Empty file or invalid CSV: no data found") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Invalid CSV format: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Could not read CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty")

    if "close" not in df.columns:
        raise ValueError("Missing required column: close")

    if df["close"].isna().all():
        raise ValueError("Invalid dataset: close column contains no valid values")

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    if df["close"].isna().any():
        raise ValueError("Invalid dataset: close column contains non-numeric or missing values")

    return df


def process(df: pd.DataFrame, window: int) -> pd.DataFrame:
    if len(df) < window:
        raise ValueError(f"Not enough rows for rolling window: rows={len(df)}, window={window}")

    result = df.copy()

    # First window-1 rows have NaN rolling_mean and are excluded from signal-rate computation.
    result["rolling_mean"] = result["close"].rolling(window=window).mean()
    valid = result["rolling_mean"].notna()

    result.loc[valid, "signal"] = (result.loc[valid, "close"] > result.loc[valid, "rolling_mean"]).astype(int)
    result.loc[~valid, "signal"] = np.nan

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal MLOps batch signal job")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--output", required=True, help="Output metrics JSON path")
    parser.add_argument("--log-file", required=True, help="Log file path")
    args = parser.parse_args()

    start_time = time.perf_counter()
    version = "unknown"

    setup_logging(args.log_file)
    logging.info("Job start")

    try:
        config = load_config(args.config)
        version = config["version"]
        logging.info(
            "Config loaded + validated | seed=%s | window=%s | version=%s",
            config["seed"],
            config["window"],
            config["version"],
        )

        df = load_dataset(args.input)
        logging.info("Rows loaded | rows=%s", len(df))

        logging.info("Processing step: rolling mean")
        processed = process(df, config["window"])

        logging.info("Processing step: signal generation")
        signal_rate = float(processed["signal"].dropna().mean())

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        metrics = {
            "version": config["version"],
            "rows_processed": int(len(df)),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": config["seed"],
            "status": "success",
        }

        write_metrics(args.output, metrics)
        logging.info("Metrics summary | %s", metrics)
        logging.info("Job end | status=success")

        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(exc),
        }

        try:
            write_metrics(args.output, error_metrics)
        finally:
            logging.exception("Job failed | latency_ms=%s | error=%s", latency_ms, exc)
            logging.info("Job end | status=error")
            print(json.dumps(error_metrics, indent=2), file=sys.stderr)

        return 1


if __name__ == "__main__":
    sys.exit(main())
