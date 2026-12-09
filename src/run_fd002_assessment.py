import sys
from pathlib import Path
base = Path(r"C:\Users\bhavy\Data-Science-Projects\aviation-mro-predictive-intelligence")
sys.path.insert(0, str(base / "src"))
from aviation_mro.ingestion.fd002 import load_fd002
from aviation_mro.preprocessing.fd002_assessment import assessment_report
zip_path = base / "data" / "raw" / "extracted" / "6. Turbofan Engine Degradation Simulation Data Set" / "CMAPSSData.zip"
t = load_fd002(zip_path)
print(assessment_report(t["train"], t["test"]))
