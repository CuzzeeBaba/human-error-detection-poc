import pandas as pd

# Load psychometric data
psych = pd.read_csv("data/psychometric.csv")

# Load logon features
users = pd.read_csv("data/user_features_labelled.csv")

# Merge psychometric scores into user features
merged = users.merge(
    psych[['user_id', 'O', 'C', 'E', 'A', 'N']],
    left_on='user',
    right_on='user_id',
    how='left'
)

# Drop duplicate user_id column
merged = merged.drop(columns=['user_id'])

print("Merged shape:", merged.shape)
print("\nFirst 5 rows:")
print(merged.head())

# Identify risky users using psychometric thresholds
# Low Conscientiousness (C < 20) AND high Neuroticism (N > 35)
# AND behavioural signals (after_hours_ratio > 0.1)
risky = merged[
    (merged['C'] < 20) |
    (merged['N'] > 45) |
    (merged['after_hours_ratio'] > 0.3)
]

print(f"\nRisky users identified: {len(risky)}")
print("\nRisky user IDs:")
print(risky['user'].tolist())

# Create proper labels
# Label 1 = insider threat risk, 0 = normal
merged['label'] = 0

# Mark high-risk users
high_risk_users = merged[
    ((merged['C'] < 20) & (merged['N'] > 35)) |
    (merged['after_hours_ratio'] > 0.4)
]['user'].tolist()

merged.loc[merged['user'].isin(high_risk_users), 'label'] = 1

print(f"\nFinal label counts:")
print(merged['label'].value_counts())
print(f"\nInsiders: {merged['label'].sum()}")
print(f"Normal: {(merged['label'] == 0).sum()}")

# Save final dataset
merged.to_csv("data/user_features_final.csv", index=False)
print("\nFinal dataset saved to data/user_features_final.csv")
print("\nReady for model building!")