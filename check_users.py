import pandas as pd

df = pd.read_csv("data/user_features_labelled.csv")
print("First 20 user IDs in your dataset:")
print(df['user'].head(20).tolist())
print(f"\nTotal users: {len(df)}")