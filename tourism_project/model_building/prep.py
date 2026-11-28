import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

df_tourism_data = pd.read_csv("tourism_project/data/tourism.csv")

# =========================
# Copy dataset
# =========================
df = df_tourism_data.copy()

# =========================================
# Data Cleaning
# =========================================

# Drop ID column
df.drop("CustomerID", axis=1, inplace=True)

# Fix inconsistent categories
df["Gender"] = df["Gender"].replace({
    "Fe Male": "Female"
})

df["MaritalStatus"] = df["MaritalStatus"].replace({
    "Unmarried": "Single"
})

# =========================================
# Split Features and Target
# =========================================

X = df.drop("ProdTaken", axis=1)
y = df["ProdTaken"]

# =========================================
# Train-Test Split
# =========================================

Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

# =========================================
# Validation
# =========================================

print("Xtrain Shape:", Xtrain.shape)
print("Xtest Shape :", Xtest.shape)
print("ytrain Shape:", ytrain.shape)
print("ytest Shape :", ytest.shape)
