"""Generate a deterministic synthetic demo; no private data or downloads."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 400
customer = np.arange(n) // 2
age = rng.integers(18, 75, n)
spend = rng.normal(80, 25, n).round(2)
signal = 0.04 * (age - 45) - 0.025 * (spend - 80) + rng.normal(0, 1.1, n)
churned = (signal > np.median(signal)).astype(int)
prediction_time = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
frame = pd.DataFrame({
    "customer_id": customer,
    "prediction_time": prediction_time.astype(str),
    "age": age,
    "monthly_spend": spend,
    "region": rng.choice(["north", "south", "east", "west"], n),
    "refund_issued": churned,
    "refund_time": (prediction_time + pd.Timedelta(days=5)).astype(str),
    "label_copy": churned,
    "churned": churned,
})
path = Path(__file__).with_name("churn_demo.csv")
frame.to_csv(path, index=False)
print(path)
