import sys
import pandas as pd
from pathlib import Path
base = Path(r"C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence")
sys.path.insert(0, str(base / "src"))
from aviation_mro.persistence.fd002_parquet import build_and_save
meta = build_and_save(
    base / "data" / "raw" / "fd002",
    base / "data" / "processed" / "fd002",
)
print(meta)
vdir = None
import aviation_mro.persistence.fd002_parquet as p
vdir = p.current_version_dir(base / "data" / "processed" / "fd002")
print("version dir:", vdir)
tr = pd.read_parquet(vdir / "train_processed.parquet")
te = pd.read_parquet(vdir / "test_processed.parquet")
tg = pd.read_parquet(vdir / "test_rul_targets.parquet")
print("train", tr.shape, "test", te.shape, "targets", tg.shape)
