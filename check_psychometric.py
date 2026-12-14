import pandas as pd

psych = pd.read_csv("data/psychometric.csv")
print("Columns:", psych.columns.tolist())
print(f"\nShape: {psych.shape}")
print("\nFirst 10 rows:")
print(psych.head(10))
print("\nAll column value counts:")
for col in psych.columns:
    print(f"\n{col}:")
    print(psych[col].value_counts().head(5))