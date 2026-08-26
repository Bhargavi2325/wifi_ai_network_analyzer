import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)

samples_per_class = 500


def generate_good(n):
    signal = rng.uniform(-55, -35, n)
    latency = rng.uniform(5, 40, n)
    packet_loss = rng.uniform(0, 1.5, n)
    throughput = rng.uniform(80, 300, n)

    return pd.DataFrame({
        "signal_strength_dbm": signal,
        "latency_ms": latency,
        "packet_loss_percent": packet_loss,
        "throughput_mbps": throughput,
        "condition": "Good"
    })


def generate_degraded(n):
    signal = rng.uniform(-72, -50, n)
    latency = rng.uniform(35, 110, n)
    packet_loss = rng.uniform(1, 6, n)
    throughput = rng.uniform(20, 120, n)

    return pd.DataFrame({
        "signal_strength_dbm": signal,
        "latency_ms": latency,
        "packet_loss_percent": packet_loss,
        "throughput_mbps": throughput,
        "condition": "Degraded"
    })


def generate_poor(n):
    signal = rng.uniform(-90, -65, n)
    latency = rng.uniform(90, 220, n)
    packet_loss = rng.uniform(4, 18, n)
    throughput = rng.uniform(2, 40, n)

    return pd.DataFrame({
        "signal_strength_dbm": signal,
        "latency_ms": latency,
        "packet_loss_percent": packet_loss,
        "throughput_mbps": throughput,
        "condition": "Poor"
    })


good = generate_good(samples_per_class)
degraded = generate_degraded(samples_per_class)
poor = generate_poor(samples_per_class)

df = pd.concat([good, degraded, poor], ignore_index=True)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df = df.round(2)

output_path = Path("data/wifi_metrics.csv")
output_path.parent.mkdir(exist_ok=True)

df.to_csv(output_path, index=False)

print("Dataset created successfully!")
print(f"Total samples: {len(df)}")
print("\nClass distribution:")
print(df["condition"].value_counts())
print(f"\nSaved to: {output_path}")