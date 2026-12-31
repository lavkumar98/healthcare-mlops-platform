
import pandas as pd
import os
import json

from evidently import Report
from evidently.presets import DataDriftPreset

# Load reference and production data
reference_data = pd.read_csv("data/processed/X_train.csv")
current_data = pd.read_csv("data/processed/production_data.csv")

# Generate drift report
report = Report([
    DataDriftPreset()
])

snapshot = report.run(
    reference_data=reference_data,
    current_data=current_data
)

# Create reports directory
os.makedirs("reports", exist_ok=True)

# Save reports
snapshot.save_html("reports/data_drift_report.html")

results = json.loads(snapshot.json())

with open("reports/data_drift_results.json", "w") as file:
    json.dump(results, file, indent=4)

# Extract drift information
drifted_columns = []
drift_count = 0
drift_share = 0
dataset_threshold = 0.5

for metric in results["metrics"]:

    config = metric.get("config", {})
    value = metric.get("value")

    if config.get("type") == "evidently:metric_v2:ValueDrift":

        if isinstance(value, (int, float)):
            if value > config.get("threshold", 0.1):
                drifted_columns.append(config["column"])

    if config.get("type") == "evidently:metric_v2:DriftedColumnsCount":
        drift_count = int(value["count"])
        drift_share = value["share"]
        dataset_threshold = config["drift_share"]

# Display monitoring results
print("\n========== DATA DRIFT MONITORING ==========")

print(f"Total columns: {len(reference_data.columns)}")
print(f"Drifted columns: {drift_count}")
print(f"Drift share: {drift_share:.0%}")

if drifted_columns:
    print("\nWARNING: Feature drift detected!")

    for column in drifted_columns:
        print(f" - {column}")
else:
    print("\nNo individual feature drift detected.")

if drift_share >= dataset_threshold:
    print("\nCRITICAL: Dataset-level drift detected!")
else:
    print("\nDataset-level drift NOT detected.")

print("\nReports generated successfully!")
print("HTML: reports/data_drift_report.html")
print("JSON: reports/data_drift_results.json")
print("===========================================\n")
