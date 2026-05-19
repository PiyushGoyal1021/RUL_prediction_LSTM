from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests


CMAPSS_COLUMNS = [
    "unit_id", "cycle", "setting_1", "setting_2", "setting_3"
] + [f"s_{i}" for i in range(1, 22)]


def read_cmapss_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] > len(CMAPSS_COLUMNS):
        df = df.iloc[:, : len(CMAPSS_COLUMNS)]
    df.columns = CMAPSS_COLUMNS
    return df


def run_simulation(base_url: str, fd: str, engine_id: int, sleep_sec: float, max_cycles: int | None) -> None:
    project_root = Path(__file__).resolve().parents[1]
    test_path = project_root / "CMaps" / f"test_{fd}.txt"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test file: {test_path}")

    df = read_cmapss_table(test_path)
    unit_df = df[df["unit_id"] == engine_id].sort_values("cycle")
    if unit_df.empty:
        raise ValueError(f"Engine {engine_id} not found in {test_path.name}")

    feature_cols = ["setting_1", "setting_2", "setting_3"] + [f"s_{i}" for i in range(1, 22)]

    print(f"Streaming {len(unit_df)} cycles for engine {engine_id} from {test_path.name}")
    streamed = 0
    for _, row in unit_df.iterrows():
        if max_cycles is not None and streamed >= max_cycles:
            break
        payload = {
            "engine_id": int(row["unit_id"]),
            "timestamp": str(pd.Timestamp.utcnow()),
            "data": {c: float(row[c]) for c in feature_cols},
        }

        resp = requests.post(f"{base_url}/ingest", json=payload, timeout=20)
        resp.raise_for_status()
        body = resp.json()

        status = body.get("status")
        if status == "warming_up":
            print(
                f"cycle={int(row['cycle'])} status=warming_up "
                f"({body['received_steps']}/{body['required_steps']})"
            )
        else:
            p = body["prediction"]
            print(
                f"cycle={int(row['cycle'])} RUL={p['predicted_rul']:.2f} "
                f"unc={p['uncertainty_std']:.2f} action={p['recommended_action']}"
            )

        streamed += 1
        time.sleep(sleep_sec)

    latest = requests.get(f"{base_url}/predict/latest", params={"engine_id": engine_id}, timeout=20)
    latest.raise_for_status()
    print("\nFinal latest prediction:")
    print(latest.json())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate real-time sensor streaming into the RUL API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="RUL API base URL")
    parser.add_argument("--fd", default="FD001", help="CMAPSS subset to stream from (FD001/FD002/etc)")
    parser.add_argument("--engine-id", type=int, default=1, help="Engine ID to stream")
    parser.add_argument("--sleep-sec", type=float, default=0.05, help="Delay between cycles")
    parser.add_argument("--max-cycles", type=int, default=None, help="Optional max cycles to stream for quick demo")
    args = parser.parse_args()

    run_simulation(
        base_url=args.base_url,
        fd=args.fd,
        engine_id=args.engine_id,
        sleep_sec=args.sleep_sec,
        max_cycles=args.max_cycles,
    )
