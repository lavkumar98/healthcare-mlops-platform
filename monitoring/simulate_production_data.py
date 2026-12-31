
import pandas as pd
import numpy as np

# Load existing test data
production_data = pd.read_csv("data/processed/X_test.csv")

# Simulate production changes
production_data["patient_visits"] *= 2.5
production_data["satisfaction_score"] -= 1.0
production_data["readmission_rate"] *= 2.0

# Save simulated production data
production_data.to_csv(
    "data/processed/production_data.csv",
    index=False
)

print("Simulated production data created successfully!")
print(production_data.head())
