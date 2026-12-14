import pandas as pd
import os
import glob

# Check what's inside the LDAP folder
ldap_files = glob.glob("data/LDAP/*.csv")
print(f"Found {len(ldap_files)} LDAP files")
print("First file:", ldap_files[0])

# Load the first LDAP file and see its structure
ldap = pd.read_csv(ldap_files[0])
print("\nLDAP columns:", ldap.columns.tolist())
print("\nFirst 5 rows:")
print(ldap.head())

# Load all LDAP files and combine
all_ldap = pd.concat([pd.read_csv(f) for f in ldap_files])
print(f"\nTotal LDAP records: {len(all_ldap)}")

# Check for any role or department info
print("\nUnique roles/departments if available:")
for col in all_ldap.columns:
    print(f"{col}: {all_ldap[col].nunique()} unique values")
    print(all_ldap[col].value_counts().head(3))
    print()