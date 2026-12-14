import pandas as pd
import numpy as np
import os

print("Loading data...")
data_path = "data/"
logon = pd.read_csv(os.path.join(data_path, "logon.csv"))

# Convert date to datetime
logon['date'] = pd.to_datetime(logon['date'])

# Extract time-based features
logon['hour'] = logon['date'].dt.hour
logon['day_of_week'] = logon['date'].dt.dayofweek
logon['is_weekend'] = (logon['day_of_week'] >= 5).astype(int)
logon['is_after_hours'] = ((logon['hour'] < 7) | (logon['hour'] > 19)).astype(int)

# Build per-user behavioural profile
print("Building user behaviour profiles...")
user_features = logon.groupby('user').agg(
    total_events       = ('id', 'count'),
    unique_pcs         = ('pc', 'nunique'),
    after_hours_logons = ('is_after_hours', 'sum'),
    weekend_logons     = ('is_weekend', 'sum'),
    avg_hour           = ('hour', 'mean'),
    std_hour           = ('hour', 'std')
).reset_index()

user_features['std_hour'] = user_features['std_hour'].fillna(0)
user_features['after_hours_ratio'] = (
    user_features['after_hours_logons'] / user_features['total_events']
)
user_features['weekend_ratio'] = (
    user_features['weekend_logons'] / user_features['total_events']
)

# Placeholder label. The real risk labels are created in identify_insiders.py
user_features['label'] = 0

# Summary
total = len(user_features)
malicious = user_features['label'].sum()
normal = total - malicious

print(f"\nTotal users: {total}")
print(f"Malicious insiders: {malicious}")
print(f"Normal users: {normal}")
print(f"\nSample of labelled data:")
print(user_features.head(10))

# Save the feature dataset
output_path = "data/user_features_labelled.csv"
user_features.to_csv(output_path, index=False)
print(f"\nLabelled dataset saved to: {output_path}")
print("\nStage 1 COMPLETE - Ready for model building!")