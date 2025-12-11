import pandas as pd
import numpy as np

# Step 1: Load dataset
df = pd.read_csv("../data/product_sales.csv")

# Step 2: View basic info
print("DATASET INFO:")
print(df.info())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nSUMMARY STATISTICS:")
print(df.describe(include="all"))


# STEP 3: Handle Missing Values


# Fill missing product_name with mode
mode_name = df["product_name"].mode()[0]
df["product_name"].fillna(mode_name, inplace=True)

print("\nAFTER IMPUTATION:")
print(df.isnull().sum())


# STEP 4: OUTLIER DETECTION (IQR)


numeric_cols = ["price", "cost", "units_sold", "promotion_frequency", "shelf_level", "profit"]

def detect_outliers(column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers

for col in numeric_cols:
    outliers = detect_outliers(col)
    print(f"\n{col.upper()} OUTLIERS: {len(outliers)} found")


# STEP 5: NORMALIZATION (Z-SCORE)

from sklearn.preprocessing import StandardScaler

numeric_cols = ["price", "cost", "units_sold", "promotion_frequency", "shelf_level", "profit"]

scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("\nSCALED DATA PREVIEW:")
print(df_scaled.head())

