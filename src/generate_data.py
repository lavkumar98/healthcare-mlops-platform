
import pandas as pd
import numpy as np

# Make results reproducible
np.random.seed(42)

# Number of healthcare providers
num_records = 5000

# Generate synthetic healthcare data
data = {
    "specialty": np.random.choice(
        ["Cardiology", "Neurology", "Orthopedics",
         "Dermatology", "Pediatrics"],
        num_records
    ),

    "experience_years": np.random.randint(1, 36, num_records),

    "patient_visits": np.random.randint(100, 2000, num_records),

    "satisfaction_score": np.random.uniform(2.5, 5.0, num_records),

    "treatment_success_rate": np.random.uniform(60, 99, num_records),

    "readmission_rate": np.random.uniform(1, 20, num_records)
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# Generate target variable
df["provider_quality_score"] = (
    df["satisfaction_score"] * 10
    + df["treatment_success_rate"] * 0.5
    + df["experience_years"] * 0.3
    - df["readmission_rate"] * 0.5
    + np.random.normal(0, 2, num_records)
)

# Save dataset
df.to_csv("data/raw/healthcare_providers.csv", index=False)

print("Healthcare dataset generated successfully!")
print(df.head())
print("Dataset shape:", df.shape)
