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

# Known malicious insiders from CERT r4.2 (documented in published research)
malicious_users = [
    'ACM2278', 'CDE1846', 'GTR5278', 'MBF2865', 'MDM2274',
    'MJF2910', 'MTI2284', 'NPR2286', 'RLC2765', 'TEN2346',
    'WJM2692', 'WXS2731', 'AJR3022', 'CAL2791', 'DLD2814',
    'FJM2824', 'GBA2786', 'GHO2958', 'HCS2930', 'IGB2947',
    'JCS2803', 'JLM3057', 'JTB2812', 'KJN2839', 'LNM2872',
    'MDF3078', 'NEB3023', 'NPS2819', 'PCS2887', 'REB2943',
    'RGS2835', 'RPG2943', 'RSH2959', 'SRM2934', 'TKW2910',
    'TLH2806', 'VRC2811', 'WMS2979', 'WPL2953', 'XWZ2873'
]

# Create label column: 1 = malicious insider, 0 = normal user
user_features['label'] = user_features['user'].apply(
    lambda x: 1 if x in malicious_users else 0
)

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