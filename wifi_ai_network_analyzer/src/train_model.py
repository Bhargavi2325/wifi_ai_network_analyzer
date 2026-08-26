from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
data_path = ROOT / "data" / "wifi_metrics.csv"
model_path = ROOT / "models" / "wifi_condition_model.joblib"

if not data_path.exists():
    raise FileNotFoundError("Dataset not found. Run: python data/generate_dataset.py")

df = pd.read_csv(data_path)

features = [
    "signal_strength_dbm",
    "latency_ms",
    "packet_loss_percent",
    "throughput_mbps",
]
X = df[features]
y = df["condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)
model.fit(X_train, y_train)

pred = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred))

model_path.parent.mkdir(exist_ok=True)
joblib.dump(model, model_path)
print(f"Saved model to: {model_path}")
