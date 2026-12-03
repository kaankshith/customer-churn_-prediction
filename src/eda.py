import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
REPORTS = ROOT / "reports"

REPORTS.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Dataset overview
print("CUSTOMER CHURN DATA ANALYSIS")
print("Dataset Shape:", df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Visualization settings
sns.set_theme(style="whitegrid")

# 1. Customer Churn Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig(REPORTS / "churn_distribution.png")
plt.close()

# 2. Churn by Contract
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.tight_layout()
plt.savefig(REPORTS / "churn_by_contract.png")
plt.close()

# 3. Monthly Charges Analysis
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.savefig(REPORTS / "monthly_charges.png")
plt.close()

# 4. Customer Tenure Analysis
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30)
plt.title("Customer Tenure Distribution")
plt.tight_layout()
plt.savefig(REPORTS / "tenure_distribution.png")
plt.close()

# 5. Payment Method Analysis
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="PaymentMethod", hue="Churn")
plt.xticks(rotation=30, ha="right")
plt.title("Churn by Payment Method")
plt.tight_layout()
plt.savefig(REPORTS / "payment_method.png")
plt.close()

print("\nEDA completed successfully!")
print("Visualizations saved in reports folder.")
