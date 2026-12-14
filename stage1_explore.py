import pandas as pd
import os

# Path to your data folder
data_path = "data/"

# Load the logon file
print("Loading logon.csv...")
logon = pd.read_csv(os.path.join(data_path, "logon.csv"))

# First look
print("\n--- SHAPE (rows, columns) ---")
print(logon.shape)

print("\n--- COLUMN NAMES ---")
print(logon.columns.tolist())

print("\n--- FIRST 5 ROWS ---")
print(logon.head())

print("\n--- DATA TYPES ---")
print(logon.dtypes)

print("\n--- MISSING VALUES ---")
print(logon.isnull().sum())

print("\n--- BASIC STATISTICS ---")
print(logon.describe())

print("\nStage 1 complete - dataset loaded successfully!")


