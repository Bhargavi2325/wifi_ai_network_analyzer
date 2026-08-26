# Wi-Fi AI Network Performance Analyzer

A beginner-friendly AI/ML prototype that analyzes Wi-Fi/network performance metrics and classifies the connection as **Good, Degraded, or Poor**.

## What it demonstrates
- Python data processing
- Network-performance metrics
- Machine learning classification
- Model evaluation
- Streamlit dashboard
- Explainable troubleshooting suggestions

## Metrics
- Signal strength (dBm)
- Latency (ms)
- Packet loss (%)
- Throughput (Mbps)

> This project uses a synthetic dataset for learning/demo purposes. It does not claim to directly capture live Wi-Fi packets.

## Run locally

```bash
pip install -r requirements.txt
python src/train_model.py
streamlit run src/app.py
```

Then open the local Streamlit URL shown in the terminal.

## Interview explanation

The project takes common network-performance measurements and uses a machine-learning classifier to identify the overall connection condition. The dashboard then provides simple troubleshooting guidance based on the input metrics.
