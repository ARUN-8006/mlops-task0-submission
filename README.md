# T0 - Minimal MLOps Batch Job

This project is a minimal MLOps-style batch job for generating a trading-style binary signal from OHLCV data.

## Features

- Loads YAML config
- Uses deterministic seed
- Validates input CSV and config
- Computes rolling mean on `close`
- Generates binary signal:
  - `1` if `close > rolling_mean`
  - `0` otherwise
- Writes machine-readable `metrics.json`
- Writes detailed `run.log`
- Runs locally and inside Docker

## Rolling Mean Handling

The first `window - 1` rows have no complete rolling window, so their `rolling_mean` is `NaN`.
These rows are excluded from signal-rate calculation.

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Build and Run

Build:

```bash
docker build -t mlops-task .
```

Run:

```bash
docker run --rm mlops-task
```

The Docker container prints final metrics JSON to stdout.

## Example metrics.json

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4922,
  "latency_ms": 127,
  "seed": 42,
  "status": "success"
}
```

Note: `latency_ms` can vary slightly by machine.
