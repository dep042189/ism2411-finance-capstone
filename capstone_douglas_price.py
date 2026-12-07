# AI USE: Generator and Explainer (I chose the regional comparisons. ChatGPT helped phrase my questions, draft code and comments, and explain terminal errors).
"""ISM2411 Capstone — Small-Business Loan Portfolio
Author: Douglas Price
Submission date: December 6, 2026

Business questions:
1. How does the median small business loan amount differ across Florida regions?
2. Which Florida region has the highest percentage of loans currently in default?
3. Which Florida region contributes the most total profit to the bank after losses are included?
"""
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# 1. LOAD
# Resolve the CSV relative to this script so the same project runs on another Mac.
project_folder = Path(__file__).resolve().parent
df = pd.read_csv(project_folder / "data" / "capstone_finance.csv")
print("Raw shape (rows, columns):", df.shape)
print(df.head().to_string(index=False))
df.info()
print("\nBlank cells by column:\n", df.isna().sum())
print("\nNumeric ranges:\n", df.describe().to_string())
print("\nExact duplicate rows:", df.duplicated().sum())
for column in ["Industry", "Region", "Loan Status"]:
    print(f"\nRaw labels for {column}:")
    for label, count in df[column].value_counts(dropna=False).items():
        print(f"  {label!r}: {count}")

# Inspection notes: record what you see before changing the data.
# The raw loan file has 5,000 rows and 11 columns. I found 40 exact duplicate rows.
# Application Date has 30 blank cells. Some dates may also be written in another
# format or contain invalid text, so I need to check them when converting to dates.
# Region is missing in 128 rows, and Credit Score is missing in 91 rows.
# Loan Amount and Profit are stored as text with dollar signs and commas.
# Negative profit represents money the bank lost, so the minus sign matters.
# Industry labels have extra spaces, inconsistent capitalization, and two
# misspellings: "Resturants" for "Restaurants" and "constrction" for "Construction".
# The median employee count is 11, but the maximum is 9,999. That value needs review.
# Column names contain spaces and capital letters, such as "Loan Amount".
# 2. CLEAN
# Use consistent column names so later calculations are easier to read.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

# Count each original loan record once.
df = df.drop_duplicates().copy()

# Combine labels that refer to the same industry.
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction",
})

# Convert dollar amounts to numbers while preserving the minus sign on losses.
for column in ["loan_amount", "profit"]:
    amounts = df[column].str.replace("$", "", regex=False)
    amounts = amounts.str.replace(",", "", regex=False)
    df[column] = pd.to_numeric(amounts)

print("Rows after removing exact duplicates:", len(df))
print("Industry labels after cleanup:", df["industry"].nunique())
# Document each decision and the reason. Keep the original CSV intact.
# Read both date formats used in the CSV. Invalid or blank dates stay missing
# so those loans can still be used for questions that do not depend on dates.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)

# Label missing regions so the loans still appear in portfolio totals.
df["region"] = df["region"].fillna("Unknown")

# Keep missing credit scores blank. Guessing a score would change how a loan
# is classified in any later comparison based on credit score.

# Treat 9,999 employees as a placeholder. Keep the rest of the loan record.
df["employees"] = df["employees"].astype("Int64")
df.loc[df["employees"] == 9999, "employees"] = pd.NA

# Check how many values are unknown after cleaning.
print("\nMissing or invalid dates:", df["application_date"].isna().sum())
print("Loans with unknown region:", df["region"].eq("Unknown").sum())
print("Missing credit scores:", df["credit_score"].isna().sum())
print("Missing employee counts:", df["employees"].isna().sum())
# 3. DERIVED COLUMNS
# 3. DERIVED COLUMNS

# Mark loans currently recorded as Default so we can count them by region.
df["is_default"] = df["loan_status"].eq("Default")

# Loans without a location stay in the cleaned CSV. Only known regions can
# answer the three geographic questions.
regional_loans = df.loc[df["region"] != "Unknown"].copy()


# 4. DESCRIPTIVE SUMMARY

print("\n--- CLEAN DATA SUMMARY ---")
print("Total cleaned loans:", len(df))
print("Loans used in regional comparisons:", len(regional_loans))
print("Loans with unknown region:", len(df) - len(regional_loans))
print(regional_loans.groupby("region").size().to_string())

chart_folder = project_folder / "charts"
chart_folder.mkdir(exist_ok=True)


# 5. BUSINESS QUESTION 1
# How does the median small-business loan amount differ across Florida regions?

median_amount = regional_loans.groupby("region")["loan_amount"].median().sort_values()

print("\n--- Q1: MEDIAN LOAN AMOUNT ---")
for region, amount in median_amount.items():
    print(f"{region}: ${amount:,.2f}")

ax = (median_amount / 1000).plot.barh(color="#286789", figsize=(8, 4))
ax.set_title("Typical small-business loan size by region")
ax.set_xlabel("Median loan amount (thousands of dollars)")
ax.set_ylabel("Florida region")
plt.tight_layout()
plt.savefig(chart_folder / "01_median_loan_amount.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding: Central Florida had the highest median loan amount at $76,500, while North and South Florida tied for the lowest at $74,000.


# 6. BUSINESS QUESTION 2
# Which region has the highest percentage of loans currently in default?

# Each region's denominator is its own loan count, so regions of different
# sizes can be compared fairly.
defaults = regional_loans.groupby("region")["is_default"].agg(["sum", "count"])
defaults.columns = ["defaults", "total_loans"]
defaults["default_pct"] = 100 * defaults["defaults"] / defaults["total_loans"]
defaults = defaults.sort_values("default_pct")

print("\n--- Q2: LOANS CURRENTLY IN DEFAULT ---")
print(defaults.round(2).to_string())

ax = defaults["default_pct"].plot.barh(color="#9C542F", figsize=(8, 4))
ax.set_title("Share of loans currently in default by region")
ax.set_xlabel("Loans in default (% of that region's loans)")
ax.set_ylabel("Florida region")
plt.tight_layout()
plt.savefig(chart_folder / "02_default_percentage.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding: South Florida had the highest share of loans currently in default at 11.03% (156 of 1,414), while Tampa Bay had the lowest at 9.35% (133 of 1,423).

# 7. BUSINESS QUESTION 3
# Which region contributes the most total bank profit after losses are included?

# Keep negative amounts in the sum so losses count against earnings.
total_profit = regional_loans.groupby("region")["profit"].sum().sort_values()

print("\n--- Q3: TOTAL BANK PROFIT AFTER LOSSES ---")
for region, profit in total_profit.items():
    print(f"{region}: ${profit:,.2f}")

colors = ["#9C542F" if profit < 0 else "#29765C" for profit in total_profit]
ax = (total_profit / 1_000_000).plot.barh(color=colors, figsize=(8, 4))
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Total bank profit after losses by region")
ax.set_xlabel("Total profit to date (millions of dollars)")
ax.set_ylabel("Florida region")
plt.tight_layout()
plt.savefig(chart_folder / "03_total_profit.png", dpi=150, bbox_inches="tight")
plt.close()

# Finding: Tampa Bay earned the most total profit at $322,082.05, while Central Florida recorded the largest loss at $710,411.50.
# Add any calculations your chosen questions need.

# 4. DESCRIPTIVE SUMMARY
# Summarize the cleaned data and record the final row count.

# 5. BUSINESS QUESTION 1
# Write your question, calculation, chart, and one-sentence interpretation.

# 6. BUSINESS QUESTION 2
# Write your question, calculation, chart, and one-sentence interpretation.

# 7. BUSINESS QUESTION 3
# Write your question, calculation, chart, and one-sentence interpretation.

# 8. SAVE CLEAN DATA
# Save a separate cleaned copy so the original CSV is available for comparison.
clean_file = project_folder / "data" / "clean_data.csv"
df.to_csv(clean_file, index=False)
print(f"\nSaved {len(df):,} cleaned rows to {clean_file.name}")

# Once cleaning is complete, save the cleaned frame to data/clean_data.csv.