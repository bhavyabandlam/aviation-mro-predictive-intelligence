import sys
from pathlib import Path
base = Path(r"C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence")
sys.path.insert(0, str(base / "src"))
from aviation_mro.ingestion.fd002 import load_fd002
from aviation_mro.targets.fd002_rul import add_train_rul, build_test_rul_targets, verify_train_rul
zip_path = base / "data" / "raw" / "extracted" / "6. Turbofan Engine Degradation Simulation Data Set" / "CMAPSSData.zip"
t = load_fd002(zip_path)
tr = add_train_rul(t["train"])
te = build_test_rul_targets(t["test"], t["rul"])
print("train shape:", tr.shape, "test targets shape:", te.shape)
print("train RUL min/max:", tr["rul"].min(), tr["rul"].max())
print("test RUL min/max:", te["rul"].min(), te["rul"].max())
print("verify:", verify_train_rul(tr))
print(tr[["unit_id","cycle","rul"]].head(3).to_string(index=False))
print(te[["unit_id","cycle","rul"]].head(3).to_string(index=False))
