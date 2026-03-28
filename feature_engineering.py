"""
Feature Engineering Script
Food Waste Optimization — Urban Institutional Kitchen (Kolkata Hostel)
======================================================================
Input  : "Dataset Propely.csv"
Outputs: "augmented_dataset.csv"   — row-level enriched original data
         "session_dataset.csv"     — per-session aggregated data with derived attendance
         "feature_summary.txt"     — quick sanity-check printout

Run with: python feature_engineering.py
Requires: pip install pandas numpy
"""

import pandas as pd
import numpy as np
import os

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
INPUT_FILE   = r"c:\hackforge'\Dataset Propely.csv"
OUT_AUGMENTED = r"c:\hackforge'\augmented_dataset.csv"
OUT_SESSION   = r"c:\hackforge'\session_dataset.csv"
OUT_SUMMARY   = r"c:\hackforge'\feature_summary.txt"

TOTAL_CAPACITY  = 500          # hostel head count (fixed cap)
PORTION_KG      = 0.35         # avg kg of food consumed per person per meal item
WASTE_SCALE     = 1           # No artificial scaling; keep real values

# Kolkata festival / academic calendar for Jun–Aug 2025
# Format: "YYYY-MM-DD"
RATH_YATRA_DATES    = ["2025-07-01"]                          # Major Kolkata festival
INDEPENDENCE_DAY    = ["2025-08-15"]                          # Public holiday (outside range but kept)
BAKRI_EID_DATES     = ["2025-06-06", "2025-06-07"]           # Just outside range → all 0s
# Semester break: most Kolkata colleges on summer break mid-May to ~Jul 10
SEMESTER_BREAK_START = "2025-06-11"   # matches dataset start
SEMESTER_BREAK_END   = "2025-07-10"
# Pre-exam / back-to-college window: Aug onwards
BACK_TO_COLLEGE_START = "2025-08-01"

# Food category popularity (higher = people prefer it, lower waste expected)
POPULARITY_SCORE = {
    "Meat":       9,
    "Rice":       7,
    "Vegetables": 5,
    "Soup":       4,
}

# Meal encoding
MEAL_ENCODING = {"Breakfast": 0, "Lunch": 1, "Dinner": 2}

# Food category encoding
FOOD_ENCODING = {"Vegetables": 0, "Rice": 1, "Soup": 2, "Meat": 3}

# Section encoding
SECTION_ENCODING = {"A": 0, "B": 1, "C": 2, "D": 3}

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load & basic clean
# ─────────────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv(INPUT_FILE)
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Date", "Meal", "Canteen_Section", "Food_Category"]).reset_index(drop=True)

print(f"  Rows loaded     : {len(df)}")
print(f"  Date range      : {df['Date'].min().date()} to {df['Date'].max().date()}")
print(f"  Columns         : {list(df.columns)}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Scale waste to 500-person capacity
# ─────────────────────────────────────────────────────────────────────────────
print("\nScaling waste values...")
df["Waste_Weight_kg"] = (df["Waste_Weight_kg"] * WASTE_SCALE).round(2)
df["Cost_Loss"]       = (df["Waste_Weight_kg"] * df["Unit_Price_per_kg"]).round(2)
print(f"  Waste range after scaling: {df['Waste_Weight_kg'].min()} – {df['Waste_Weight_kg'].max()} kg")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Calendar features
# ─────────────────────────────────────────────────────────────────────────────
print("\nEngineering calendar features...")
df["day_of_week"]    = df["Date"].dt.dayofweek          # 0=Mon, 6=Sun
df["day_name"]       = df["Date"].dt.day_name()
df["month"]          = df["Date"].dt.month
df["day_of_month"]   = df["Date"].dt.day
df["week_of_month"]  = ((df["Date"].dt.day - 1) // 7) + 1
df["is_weekend"]     = df["day_of_week"].isin([5, 6]).astype(int)  # Sat=5, Sun=6

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Festival / holiday flags (Kolkata-specific, Jun–Aug 2025)
# ─────────────────────────────────────────────────────────────────────────────
print("Engineering festival / holiday flags...")
rath_yatra_dates = pd.to_datetime(RATH_YATRA_DATES)
indep_day_dates  = pd.to_datetime(INDEPENDENCE_DAY)
eid_dates        = pd.to_datetime(BAKRI_EID_DATES)

df["is_rath_yatra"]       = df["Date"].isin(rath_yatra_dates).astype(int)
df["is_independence_day"] = df["Date"].isin(indep_day_dates).astype(int)
df["is_eid"]              = df["Date"].isin(eid_dates).astype(int)

# Semester break window (Jun 11 – Jul 10): fewer students on campus
df["is_semester_break"] = (
    (df["Date"] >= pd.to_datetime(SEMESTER_BREAK_START)) &
    (df["Date"] <= pd.to_datetime(SEMESTER_BREAK_END))
).astype(int)

# Back-to-college window (Aug 1 onwards): students return, attendance rises
df["is_back_to_college"] = (
    df["Date"] >= pd.to_datetime(BACK_TO_COLLEGE_START)
).astype(int)

# Composite: any high-impact day (weekend OR major festival)
df["is_high_absence_day"] = (
    (df["is_weekend"] == 1) |
    (df["is_rath_yatra"] == 1) |
    (df["is_independence_day"] == 1)
).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Food / menu features
# ─────────────────────────────────────────────────────────────────────────────
print("Engineering food features...")
df["meal_encoded"]          = df["Meal"].map(MEAL_ENCODING)
df["food_category_encoded"] = df["Food_Category"].map(FOOD_ENCODING)
df["item_popularity_score"] = df["Food_Category"].map(POPULARITY_SCORE)
df["section_encoded"]       = df["Canteen_Section"].map(SECTION_ENCODING)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Save augmented row-level dataset
# ─────────────────────────────────────────────────────────────────────────────
df.to_csv(OUT_AUGMENTED, index=False)
print(f"\nAugmented dataset saved → {OUT_AUGMENTED}")
print(f"  Shape: {df.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Aggregate per SESSION (Date × Meal × Canteen_Section)
#           and derive ATTENDANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\nAggregating into session-level dataset...")

SESSION_KEYS = ["Date", "Meal", "Canteen_Section"]

# Calendar / flag columns are repeated identically per session; take first
FLAG_COLS = [
    "day_of_week", "day_name", "month", "day_of_month", "week_of_month",
    "is_weekend", "is_rath_yatra", "is_independence_day", "is_eid",
    "is_semester_break", "is_back_to_college", "is_high_absence_day",
    "meal_encoded", "section_encoded"
]

agg_dict = {
    "Waste_Weight_kg": "sum",
    "Cost_Loss":       "sum",
}
# Add first-value aggregation for all flag cols
for col in FLAG_COLS:
    agg_dict[col] = "first"

session_df = df.groupby(SESSION_KEYS).agg(agg_dict).reset_index()

# Derive attendance: cap = TOTAL_CAPACITY (per section = 500/4 = 125)
SECTION_CAP = TOTAL_CAPACITY // 4   # 125 per section

session_df["meals_wasted"]      = (session_df["Waste_Weight_kg"] / PORTION_KG).round(0).astype(int)
session_df["estimated_attendance"] = (SECTION_CAP - session_df["meals_wasted"]).clip(lower=0, upper=SECTION_CAP)
session_df["waste_rate_pct"]    = ((session_df["meals_wasted"] / SECTION_CAP) * 100).round(1)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Lag features on session dataset (sorted by Date, Meal, Section)
# ─────────────────────────────────────────────────────────────────────────────
print("Engineering lag / rolling features...")

session_df = session_df.sort_values(SESSION_KEYS).reset_index(drop=True)

# Lag within each (Meal, Canteen_Section) group
grp = session_df.groupby(["Meal", "Canteen_Section"])

session_df["waste_lag_1"]      = grp["Waste_Weight_kg"].shift(1)   # previous day, same session
session_df["waste_lag_7"]      = grp["Waste_Weight_kg"].shift(7)   # same day last week
session_df["waste_lag_14"]     = grp["Waste_Weight_kg"].shift(14)  # same day two weeks ago
session_df["waste_rolling_3"]  = grp["Waste_Weight_kg"].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean()
).round(2)
session_df["attendance_lag_1"] = grp["estimated_attendance"].shift(1)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — Save session dataset
# ─────────────────────────────────────────────────────────────────────────────
session_df.to_csv(OUT_SESSION, index=False)
print(f"Session dataset saved → {OUT_SESSION}")
print(f"  Shape: {session_df.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 10 — Sanity checks & summary report
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SANITY CHECKS")
print("="*60)

lines = []
lines.append("="*60)
lines.append("FEATURE ENGINEERING SUMMARY")
lines.append("="*60)

lines.append(f"\nInput rows        : {len(df)}")
lines.append(f"Session rows      : {len(session_df)}")
lines.append(f"Date range        : {df['Date'].min().date()} to {df['Date'].max().date()}")

lines.append(f"\n--- Attendance (per session, per section) ---")
lines.append(f"Min attendance    : {session_df['estimated_attendance'].min()}")
lines.append(f"Max attendance    : {session_df['estimated_attendance'].max()}")
lines.append(f"Mean attendance   : {session_df['estimated_attendance'].mean():.1f}")
lines.append(f"Section cap       : {SECTION_CAP}")

lines.append(f"\n--- Waste Rate ---")
lines.append(f"Min waste rate    : {session_df['waste_rate_pct'].min()}%")
lines.append(f"Max waste rate    : {session_df['waste_rate_pct'].max()}%")
lines.append(f"Mean waste rate   : {session_df['waste_rate_pct'].mean():.1f}%")

# Weekend effect
weekend_attend  = session_df[session_df["is_weekend"]==1]["estimated_attendance"].mean()
weekday_attend  = session_df[session_df["is_weekend"]==0]["estimated_attendance"].mean()
lines.append(f"\n--- Weekend Effect ---")
lines.append(f"Avg attendance weekend : {weekend_attend:.1f}")
lines.append(f"Avg attendance weekday : {weekday_attend:.1f}")
lines.append(f"Drop on weekends       : {((weekday_attend - weekend_attend)/weekday_attend*100):.1f}%")

# Rath Yatra effect
ry_attend     = session_df[session_df["is_rath_yatra"]==1]["estimated_attendance"].mean()
normal_attend = session_df[session_df["is_rath_yatra"]==0]["estimated_attendance"].mean()
lines.append(f"\n--- Rath Yatra Effect ---")
lines.append(f"Rath Yatra avg attendance : {ry_attend:.1f}")
lines.append(f"Normal day avg attendance  : {normal_attend:.1f}")

# Semester break vs back-to-college
break_waste = session_df[session_df["is_semester_break"]==1]["Waste_Weight_kg"].mean()
back_waste  = session_df[session_df["is_back_to_college"]==1]["Waste_Weight_kg"].mean()
lines.append(f"\n--- Semester Break vs Back-to-College ---")
lines.append(f"Avg waste during break     : {break_waste:.2f} kg")
lines.append(f"Avg waste after return     : {back_waste:.2f} kg")

# Flag column counts
lines.append(f"\n--- Flag Counts (sessions) ---")
for col in ["is_weekend", "is_rath_yatra", "is_semester_break", "is_back_to_college", "is_high_absence_day"]:
    lines.append(f"  {col:<30}: {session_df[col].sum()} sessions")

lines.append(f"\n--- Sample rows (session_dataset) ---")
lines.append(session_df[["Date","Meal","Canteen_Section","Waste_Weight_kg",
                          "estimated_attendance","is_weekend","is_rath_yatra",
                          "waste_lag_1","waste_rolling_3"]].head(10).to_string(index=False))

lines.append("\n--- Features ready for ML model ---")
ml_features = [
    "day_of_week", "month", "week_of_month", "is_weekend",
    "is_rath_yatra", "is_independence_day", "is_semester_break",
    "is_back_to_college", "is_high_absence_day",
    "meal_encoded", "food_category_encoded", "item_popularity_score",
    "waste_lag_1", "waste_lag_7", "waste_rolling_3", "attendance_lag_1"
]
lines.append(f"Total features    : {len(ml_features)}")
for f in ml_features:
    lines.append(f"  • {f}")

lines.append("\nTarget variable   : estimated_attendance (session_dataset.csv)")
lines.append("Secondary target  : Waste_Weight_kg (for waste prediction model)")

report = "\n".join(lines)
print(report)

with open(OUT_SUMMARY, "w") as f:
    f.write(report)

print(f"\nSummary saved → {OUT_SUMMARY}")
print("\n✅ Feature engineering complete.")
print(f"   augmented_dataset.csv → {df.shape[0]} rows, {df.shape[1]} columns")
print(f"   session_dataset.csv   → {session_df.shape[0]} rows, {session_df.shape[1]} columns")
