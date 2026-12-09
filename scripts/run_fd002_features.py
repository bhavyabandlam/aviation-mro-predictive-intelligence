import sys
from pathlib import Path
base = Path(r"C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence")
sys.path.insert(0, str(base / "src"))
from aviation_mro.ingestion.fd002 import load_fd002
from aviation_mro.targets.fd002_rul import add_train_rul
from aviation_mro.features.fd002_features import add_sensor_features
zip_path = base / "data" / "raw" / "extracted" / "6. Turbofan Engine Degradation Simulation Data Set" / "CMAPSSData.zip"
t = load_fd002(zip_path)
tr = add_train_rul(t["train"])
fe = add_sensor_features(tr)
print("original cols:", tr.shape[1], "new cols:", fe.shape[1], "added:", fe.shape[1]-tr.shape[1])
print("new feature sample cols:", [c for c in fe.columns if c.startswith("sensor_01_")])
print(fe[["unit_id","cycle","sensor_01","sensor_01_lag1","sensor_01_diff1","sensor_01_rollmean5","sensor_01_rollstd5"]].head(6).to_string(index=False))
