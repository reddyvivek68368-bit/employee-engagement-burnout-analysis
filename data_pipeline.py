"""
data_pipeline.py
-----------------
HR Analytics data processing pipeline for the
"Employee Engagement, Satisfaction, and Burnout Diagnostic Analysis
at Palo Alto Networks" project.

Responsibilities:
    1. Load a user-supplied CSV, or generate a realistic synthetic
       dataset that mirrors the classic IBM HR Analytics schema.
    2. Validate / clean the data (missing values, ordinal ranges).
    3. Engineer three core analytical constructs:
         - Engagement Index        (0-100, standardized composite)
         - Burnout Risk Score       (0-100 + Low/Medium/High category)
         - Workload Stress Indicator (0-100 + category)

The module is intentionally dependency-light (pandas + numpy only)
so it can be imported by the Streamlit app or run standalone for
testing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

ORDINAL_COLUMNS = [
    "EnvironmentSatisfaction",
    "JobInvolvement",
    "JobSatisfaction",
    "RelationshipSatisfaction",
    "WorkLifeBalance",
]

ENGAGEMENT_COMPONENTS = [
    "JobInvolvement",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
]

TRAVEL_WEIGHTS = {
    "Non-Travel": 0.15,
    "Travel_Rarely": 0.45,
    "Travel_Frequently": 0.9,
}

DEPARTMENTS = ["Sales", "Research & Development", "Human Resources"]

JOB_ROLES_BY_DEPT = {
    "Sales": ["Sales Executive", "Sales Representative", "Manager"],
    "Research & Development": [
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Research Director",
        "Manager",
    ],
    "Human Resources": ["Human Resources", "Manager"],
}

MANAGERS = [
    "A. Ramirez", "B. Chen", "C. Okafor", "D. Singh", "E. Novak",
    "F. Alvarado", "G. Petrov", "H. Yamamoto", "I. Larsen", "J. Mensah",
]

RNG_SEED = 42


# --------------------------------------------------------------------------
# 1. Data loading / synthetic generation
# --------------------------------------------------------------------------

def generate_synthetic_data(n: int = 1500, seed: int = RNG_SEED) -> pd.DataFrame:
    """
    Generates a realistic synthetic HR dataset with built-in correlations
    (e.g. OverTime + low WorkLifeBalance skewing satisfaction downward)
    so that downstream dashboards show meaningful, non-random patterns.
    """
    rng = np.random.default_rng(seed)
    rows = []

    for i in range(n):
        department = rng.choice(DEPARTMENTS, p=[0.35, 0.55, 0.10])
        job_role = rng.choice(JOB_ROLES_BY_DEPT[department])
        job_level = int(rng.choice([1, 2, 3, 4, 5], p=[0.35, 0.30, 0.20, 0.10, 0.05]))
        age = int(np.clip(rng.normal(37, 9), 20, 60))
        years_at_company = int(np.clip(rng.exponential(5), 0, min(age - 18, 37)))
        years_in_role = int(np.clip(years_at_company * rng.uniform(0.3, 1.0), 0, years_at_company))
        distance_from_home = int(np.clip(rng.exponential(8), 1, 29))
        business_travel = rng.choice(
            ["Non-Travel", "Travel_Rarely", "Travel_Frequently"], p=[0.10, 0.70, 0.20]
        )

        # OverTime probability rises for lower job levels & frequent travel
        ot_base_prob = 0.28 + (0.10 if job_level <= 2 else 0) + (
            0.10 if business_travel == "Travel_Frequently" else 0
        )
        overtime = rng.choice(["Yes", "No"], p=[min(ot_base_prob, 0.85), 1 - min(ot_base_prob, 0.85)])

        # Work-life balance skews lower when OverTime == Yes
        if overtime == "Yes":
            work_life_balance = int(rng.choice([1, 2, 3, 4], p=[0.25, 0.40, 0.25, 0.10]))
        else:
            work_life_balance = int(rng.choice([1, 2, 3, 4], p=[0.05, 0.20, 0.45, 0.30]))

        # Satisfaction / involvement scores correlate loosely with WLB
        wlb_shift = (work_life_balance - 2.5) * 0.35
        env_sat = int(np.clip(round(rng.normal(2.5 + wlb_shift, 0.9)), 1, 4))
        job_sat = int(np.clip(round(rng.normal(2.5 + wlb_shift, 0.9)), 1, 4))
        job_inv = int(np.clip(round(rng.normal(2.6 + wlb_shift * 0.6, 0.85)), 1, 4))
        rel_sat = int(np.clip(round(rng.normal(2.6 + wlb_shift * 0.4, 0.9)), 1, 4))

        # Attrition more likely with low engagement + overtime
        attr_score = (
            0.12
            + (0.15 if overtime == "Yes" else 0)
            + (0.10 if work_life_balance <= 2 else 0)
            + (0.08 if job_sat <= 2 else 0)
        )
        attrition = rng.choice(["Yes", "No"], p=[min(attr_score, 0.7), 1 - min(attr_score, 0.7)])

        manager = rng.choice(MANAGERS)

        rows.append(
            dict(
                EmployeeID=f"PAN-{10000 + i}",
                Age=age,
                Attrition=attrition,
                BusinessTravel=business_travel,
                Department=department,
                DistanceFromHome=distance_from_home,
                EnvironmentSatisfaction=env_sat,
                JobInvolvement=job_inv,
                JobLevel=job_level,
                JobRole=job_role,
                JobSatisfaction=job_sat,
                OverTime=overtime,
                RelationshipSatisfaction=rel_sat,
                WorkLifeBalance=work_life_balance,
                YearsAtCompany=years_at_company,
                YearsInCurrentRole=years_in_role,
                ManagerName=manager,
            )
        )

    df = pd.DataFrame(rows)

    # Sprinkle a few missing values to exercise the validation logic
    for col in ORDINAL_COLUMNS + ["DistanceFromHome", "YearsInCurrentRole"]:
        missing_idx = rng.choice(df.index, size=max(1, int(0.015 * len(df))), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


def load_data(uploaded_file=None, csv_path: str | None = None) -> pd.DataFrame:
    """
    Loads a dataset from (in priority order): an uploaded file object,
    an explicit csv_path, or falls back to a freshly generated
    synthetic dataset so the app always runs out of the box.
    """
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif csv_path:
        df = pd.read_csv(csv_path)
    else:
        df = generate_synthetic_data()
    return df


# --------------------------------------------------------------------------
# 2. Validation & cleaning
# --------------------------------------------------------------------------

def validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Fills missing numeric values with column median.
    - Fills missing categorical values with column mode.
    - Clips all ordinal 1-4 scales into valid bounds.
    - Normalizes Yes/No text fields.
    """
    df = df.copy()

    # Ensure expected columns exist; create sane defaults if a user CSV omits one
    defaults = {
        "Age": 35, "Attrition": "No", "BusinessTravel": "Travel_Rarely",
        "Department": "Research & Development", "DistanceFromHome": 5,
        "EnvironmentSatisfaction": 3, "JobInvolvement": 3, "JobLevel": 2,
        "JobRole": "Research Scientist", "JobSatisfaction": 3, "OverTime": "No",
        "RelationshipSatisfaction": 3, "WorkLifeBalance": 3, "YearsAtCompany": 3,
        "YearsInCurrentRole": 2, "ManagerName": "Unassigned",
    }
    for col, default_val in defaults.items():
        if col not in df.columns:
            df[col] = default_val

    numeric_cols = [
        "Age", "DistanceFromHome", "EnvironmentSatisfaction", "JobInvolvement",
        "JobLevel", "JobSatisfaction", "RelationshipSatisfaction",
        "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    categorical_cols = ["Attrition", "BusinessTravel", "Department", "JobRole", "OverTime", "ManagerName"]
    for col in categorical_cols:
        df[col] = df[col].astype("object")
        mode_val = df[col].mode(dropna=True)
        fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
        df[col] = df[col].fillna(fill_val)

    # Validate / clip ordinal 1-4 scales
    for col in ORDINAL_COLUMNS:
        df[col] = df[col].round().clip(lower=1, upper=4).astype(int)

    df["OverTime"] = df["OverTime"].astype(str).str.strip().str.title()
    df["OverTime"] = df["OverTime"].where(df["OverTime"].isin(["Yes", "No"]), "No")

    df["Attrition"] = df["Attrition"].astype(str).str.strip().str.title()
    df["Attrition"] = df["Attrition"].where(df["Attrition"].isin(["Yes", "No"]), "No")

    df["BusinessTravel"] = df["BusinessTravel"].where(
        df["BusinessTravel"].isin(TRAVEL_WEIGHTS.keys()), "Travel_Rarely"
    )

    df["JobLevel"] = df["JobLevel"].round().clip(lower=1, upper=5).astype(int)
    df["Age"] = df["Age"].round().clip(lower=18, upper=70).astype(int)
    df["DistanceFromHome"] = df["DistanceFromHome"].round().clip(lower=1, upper=50).astype(int)
    df["YearsAtCompany"] = df["YearsAtCompany"].round().clip(lower=0, upper=45).astype(int)
    df["YearsInCurrentRole"] = df["YearsInCurrentRole"].round().clip(lower=0, upper=df["YearsAtCompany"].max() + 1).astype(int)
    df["YearsInCurrentRole"] = df[["YearsInCurrentRole", "YearsAtCompany"]].min(axis=1)

    if "EmployeeID" not in df.columns:
        df["EmployeeID"] = [f"EMP-{1000 + i}" for i in range(len(df))]

    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Feature engineering
# --------------------------------------------------------------------------

def _zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def compute_engagement_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engagement Index: standardized composite (z-score average) of
    JobInvolvement, JobSatisfaction, EnvironmentSatisfaction and
    RelationshipSatisfaction, rescaled to an intuitive 0-100 range.
    """
    df = df.copy()
    z_components = pd.DataFrame({c: _zscore(df[c]) for c in ENGAGEMENT_COMPONENTS})
    composite_z = z_components.mean(axis=1)

    # Rescale z-scores (~ -3 to 3) to a friendly 0-100 index using a
    # min-max transform anchored on the observed distribution.
    min_z, max_z = composite_z.min(), composite_z.max()
    if max_z - min_z == 0:
        df["EngagementIndex"] = 50.0
    else:
        df["EngagementIndex"] = ((composite_z - min_z) / (max_z - min_z)) * 100

    df["EngagementIndex"] = df["EngagementIndex"].round(1)

    bins = [-0.1, 40, 70, 100.1]
    labels = ["Low", "Moderate", "High"]
    df["EngagementTier"] = pd.cut(df["EngagementIndex"], bins=bins, labels=labels)

    return df


def compute_burnout_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Burnout Risk Score (0-100): driven primarily by the OverTime flag and
    WorkLifeBalance <= 2 trigger, with secondary contributions from low
    EnvironmentSatisfaction / JobSatisfaction and long commute distance.
    Categorized into Low / Medium / High risk levels.
    """
    df = df.copy()

    score = np.zeros(len(df))

    # Primary drivers (as specified)
    score += np.where(df["OverTime"] == "Yes", 35, 0)
    score += np.where(df["WorkLifeBalance"] <= 2, 30, 0)

    # Secondary drivers
    score += np.where(df["EnvironmentSatisfaction"] <= 2, 12, 0)
    score += np.where(df["JobSatisfaction"] <= 2, 12, 0)
    score += np.where(df["DistanceFromHome"] >= 15, 6, 0)
    score += np.where(df["BusinessTravel"] == "Travel_Frequently", 5, 0)

    df["BurnoutRiskScore"] = np.clip(score, 0, 100).round(1)

    bins = [-0.1, 30, 60, 100.1]
    labels = ["Low", "Medium", "High"]
    df["BurnoutRiskLevel"] = pd.cut(df["BurnoutRiskScore"], bins=bins, labels=labels)

    return df


def compute_workload_stress(df: pd.DataFrame) -> pd.DataFrame:
    """
    Workload Stress Indicator (0-100): combines travel-frequency weight
    with overtime intensity (OverTime flag + low WorkLifeBalance acting
    as a proxy for sustained overtime intensity).
    """
    df = df.copy()

    travel_weight = df["BusinessTravel"].map(TRAVEL_WEIGHTS).fillna(0.45)
    overtime_intensity = np.where(
        df["OverTime"] == "Yes",
        1.0 - (df["WorkLifeBalance"] - 1) / 3 * 0.4,  # 0.6-1.0 range when OT=Yes
        0.15,
    )

    raw = (travel_weight * 0.45 + overtime_intensity * 0.55) * 100
    df["WorkloadStressScore"] = np.clip(raw, 0, 100).round(1)

    bins = [-0.1, 35, 65, 100.1]
    labels = ["Low", "Moderate", "High"]
    df["WorkloadStressLevel"] = pd.cut(df["WorkloadStressScore"], bins=bins, labels=labels)

    return df


def run_pipeline(uploaded_file=None, csv_path: str | None = None) -> pd.DataFrame:
    """Convenience wrapper: load -> validate -> engineer all metrics."""
    df = load_data(uploaded_file=uploaded_file, csv_path=csv_path)
    df = validate_and_clean(df)
    df = compute_engagement_index(df)
    df = compute_burnout_risk(df)
    df = compute_workload_stress(df)
    return df


if __name__ == "__main__":
    # Quick smoke test
    out = run_pipeline()
    print(out.shape)
    print(out[["EngagementIndex", "EngagementTier", "BurnoutRiskScore",
               "BurnoutRiskLevel", "WorkloadStressScore", "WorkloadStressLevel"]].describe(include="all"))
