"""
app.py
------
Streamlit dashboard: "Employee Engagement, Satisfaction, and Burnout
Diagnostic Analysis at Palo Alto Networks"

Run with:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_pipeline import run_pipeline

# --------------------------------------------------------------------------
# Page config & light styling
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="PAN | Engagement & Burnout Diagnostic",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main > div {padding-top: 1.2rem;}
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e6e6e6;
        border-radius: 10px;
        padding: 14px 16px 8px 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetricLabel"] {font-weight: 600; color: #4a4a4a;}
    .section-header {
        font-size: 1.35rem;
        font-weight: 700;
        margin-top: 0.6rem;
        margin-bottom: 0.2rem;
        color: #1a1a2e;
        border-left: 5px solid #FA582D;
        padding-left: 10px;
    }
    .section-sub {color: #6b6b6b; margin-bottom: 1rem; font-size: 0.92rem;}
    .alert-card {
        background-color: #FFF4F1;
        border-left: 5px solid #E8491D;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAN_ACCENT = "#FA582D"  # Palo Alto Networks-style accent (orange)
RISK_COLORS = {"Low": "#2E7D32", "Medium": "#F9A825", "High": "#C62828"}
TIER_COLORS = {"Low": "#C62828", "Moderate": "#F9A825", "High": "#2E7D32"}
STRESS_COLORS = {"Low": "#2E7D32", "Moderate": "#F9A825", "High": "#C62828"}


# --------------------------------------------------------------------------
# Data loading (cached)
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_and_process(file_bytes, seed_flag: bool):
    if file_bytes is not None:
        import io
        df = run_pipeline(uploaded_file=io.BytesIO(file_bytes))
    else:
        df = run_pipeline()
    return df


with st.sidebar:
    st.markdown("## 📊 PAN Diagnostic")
    st.caption("Employee Engagement, Satisfaction & Burnout Analysis")
    st.divider()

    st.markdown("#### Data Source")
    uploaded = st.file_uploader("Upload HR CSV (optional)", type=["csv"])
    file_bytes = uploaded.read() if uploaded is not None else None

df = load_and_process(file_bytes, True)

# --------------------------------------------------------------------------
# Sidebar filters
# --------------------------------------------------------------------------

with st.sidebar:
    st.divider()
    st.markdown("#### Filters")

    departments = sorted(df["Department"].unique().tolist())
    selected_departments = st.multiselect(
        "Department", options=departments, default=departments
    )

    filtered_roles_pool = df[df["Department"].isin(selected_departments)]["JobRole"].unique().tolist()
    selected_roles = st.multiselect(
        "Job Role", options=sorted(filtered_roles_pool), default=sorted(filtered_roles_pool)
    )

    overtime_choice = st.radio(
        "OverTime Status", options=["All", "Yes", "No"], index=0, horizontal=True
    )

    engagement_threshold = st.slider(
        "Minimum Engagement Index", min_value=0, max_value=100, value=0, step=5,
        help="Show only employees at or above this Engagement Index."
    )

    min_tenure, max_tenure = int(df["YearsAtCompany"].min()), int(df["YearsAtCompany"].max())
    tenure_range = st.slider(
        "Tenure Range (Years at Company)",
        min_value=min_tenure, max_value=max_tenure,
        value=(min_tenure, max_tenure),
    )

    st.divider()
    st.caption(f"Dataset size: **{len(df):,}** employees")
    st.caption("Data refreshes automatically when filters change.")

# --------------------------------------------------------------------------
# Apply filters
# --------------------------------------------------------------------------

fdf = df[
    df["Department"].isin(selected_departments)
    & df["JobRole"].isin(selected_roles)
    & df["EngagementIndex"].ge(engagement_threshold)
    & df["YearsAtCompany"].between(tenure_range[0], tenure_range[1])
].copy()

if overtime_choice != "All":
    fdf = fdf[fdf["OverTime"] == overtime_choice]

if fdf.empty:
    st.warning("No employees match the current filter selection. Try widening your filters.")
    st.stop()

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.title("Employee Engagement, Satisfaction & Burnout Diagnostic")
st.caption(
    "A diagnostic analytics dashboard for Palo Alto Networks HR — "
    "surfacing engagement health, burnout risk, and career-stage dynamics "
    "to support proactive, data-driven people decisions."
)
st.markdown(f"**Employees in current view:** {len(fdf):,} of {len(df):,} total")
st.divider()


# ==========================================================================
# MODULE 1 — Engagement Health Overview
# ==========================================================================

st.markdown('<div class="section-header">Module 1 · Engagement Health Overview</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Organization-wide engagement metrics and satisfaction distributions</div>', unsafe_allow_html=True)

m1c1, m1c2, m1c3, m1c4 = st.columns(4)
avg_engagement = fdf["EngagementIndex"].mean()
pct_high_engagement = (fdf["EngagementTier"] == "High").mean() * 100
pct_low_engagement = (fdf["EngagementTier"] == "Low").mean() * 100
attrition_rate = (fdf["Attrition"] == "Yes").mean() * 100

m1c1.metric("Avg. Engagement Index", f"{avg_engagement:.1f} / 100")
m1c2.metric("High Engagement", f"{pct_high_engagement:.1f}%", help="Share of employees in the High engagement tier")
m1c3.metric("Low Engagement", f"{pct_low_engagement:.1f}%", delta=f"-{pct_low_engagement:.1f}%" if pct_low_engagement > 15 else None, delta_color="inverse")
m1c4.metric("Attrition Rate (view)", f"{attrition_rate:.1f}%")

row1c1, row1c2 = st.columns([1.1, 1])

with row1c1:
    tier_counts = fdf["EngagementTier"].value_counts().reindex(["Low", "Moderate", "High"]).fillna(0)
    fig_tier = go.Figure(
        go.Bar(
            x=tier_counts.index.astype(str),
            y=tier_counts.values,
            marker_color=[TIER_COLORS[t] for t in tier_counts.index.astype(str)],
            text=tier_counts.values.astype(int),
            textposition="outside",
        )
    )
    fig_tier.update_layout(
        title="Engagement Tier Distribution",
        xaxis_title="Engagement Tier", yaxis_title="Employee Count",
        height=360, margin=dict(t=50, b=10, l=10, r=10),
    )
    st.plotly_chart(fig_tier, use_container_width=True)

with row1c2:
    fig_hist = px.histogram(
        fdf, x="EngagementIndex", nbins=25, color_discrete_sequence=[PAN_ACCENT],
        title="Engagement Index Distribution",
    )
    fig_hist.add_vline(x=avg_engagement, line_dash="dash", line_color="black",
                        annotation_text=f"Mean: {avg_engagement:.1f}")
    fig_hist.update_layout(height=360, margin=dict(t=50, b=10, l=10, r=10),
                            xaxis_title="Engagement Index", yaxis_title="Count")
    st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("##### Satisfaction Component Breakdown")
sat_components = ["JobInvolvement", "JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]
sat_long = fdf[sat_components].melt(var_name="Dimension", value_name="Score")
fig_box = px.box(
    sat_long, x="Dimension", y="Score", color="Dimension",
    color_discrete_sequence=px.colors.qualitative.Safe,
    points=False,
)
fig_box.update_layout(showlegend=False, height=360, margin=dict(t=20, b=10, l=10, r=10),
                       yaxis=dict(dtick=1, range=[0.5, 4.5]))
st.plotly_chart(fig_box, use_container_width=True)


# ==========================================================================
# MODULE 2 — Burnout Risk Dashboard
# ==========================================================================

st.divider()
st.markdown('<div class="section-header">Module 2 · Burnout Risk Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">High-risk employee segments and overtime / work-life imbalance dynamics</div>', unsafe_allow_html=True)

m2c1, m2c2, m2c3, m2c4 = st.columns(4)
avg_burnout = fdf["BurnoutRiskScore"].mean()
pct_high_risk = (fdf["BurnoutRiskLevel"] == "High").mean() * 100
pct_overtime = (fdf["OverTime"] == "Yes").mean() * 100
pct_poor_wlb = (fdf["WorkLifeBalance"] <= 2).mean() * 100

m2c1.metric("Avg. Burnout Risk Score", f"{avg_burnout:.1f} / 100")
m2c2.metric("High Burnout Risk", f"{pct_high_risk:.1f}%")
m2c3.metric("Working OverTime", f"{pct_overtime:.1f}%")
m2c4.metric("Poor Work-Life Balance", f"{pct_poor_wlb:.1f}%")

row2c1, row2c2 = st.columns([1, 1.15])

with row2c1:
    risk_counts = fdf["BurnoutRiskLevel"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    fig_risk_pie = go.Figure(
        go.Pie(
            labels=risk_counts.index.astype(str),
            values=risk_counts.values,
            hole=0.5,
            marker_colors=[RISK_COLORS[r] for r in risk_counts.index.astype(str)],
            textinfo="label+percent",
        )
    )
    fig_risk_pie.update_layout(title="Burnout Risk Level Distribution", height=380,
                                margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig_risk_pie, use_container_width=True)

with row2c2:
    heat = fdf.groupby(["OverTime", "WorkLifeBalance"]).size().reset_index(name="Count")
    heat_pivot = heat.pivot(index="OverTime", columns="WorkLifeBalance", values="Count").fillna(0)
    fig_heat = px.imshow(
        heat_pivot, text_auto=True, color_continuous_scale="OrRd",
        labels=dict(x="Work-Life Balance (1=Bad, 4=Best)", y="OverTime", color="Employees"),
        title="Overtime × Work-Life Balance Heatmap",
    )
    fig_heat.update_layout(height=380, margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig_heat, use_container_width=True)

row2c3, row2c4 = st.columns(2)

with row2c3:
    dept_risk = fdf.groupby("Department")["BurnoutRiskScore"].mean().sort_values(ascending=False).reset_index()
    fig_dept_risk = px.bar(
        dept_risk, x="BurnoutRiskScore", y="Department", orientation="h",
        color="BurnoutRiskScore", color_continuous_scale="OrRd",
        title="Avg. Burnout Risk Score by Department",
    )
    fig_dept_risk.update_layout(height=340, margin=dict(t=50, b=10, l=10, r=10), coloraxis_showscale=False)
    st.plotly_chart(fig_dept_risk, use_container_width=True)

with row2c4:
    stress_counts = fdf["WorkloadStressLevel"].value_counts().reindex(["Low", "Moderate", "High"]).fillna(0)
    fig_stress = go.Figure(
        go.Bar(
            x=stress_counts.index.astype(str), y=stress_counts.values,
            marker_color=[STRESS_COLORS[s] for s in stress_counts.index.astype(str)],
            text=stress_counts.values.astype(int), textposition="outside",
        )
    )
    fig_stress.update_layout(title="Workload Stress Indicator Distribution",
                              xaxis_title="Stress Level", yaxis_title="Employee Count",
                              height=340, margin=dict(t=50, b=10, l=10, r=10))
    st.plotly_chart(fig_stress, use_container_width=True)

with st.expander("🔎 View High Burnout Risk Employees (detail table)"):
    high_risk_tbl = fdf[fdf["BurnoutRiskLevel"] == "High"][
        ["EmployeeID", "Department", "JobRole", "ManagerName", "OverTime",
         "WorkLifeBalance", "BurnoutRiskScore", "EngagementIndex", "YearsAtCompany"]
    ].sort_values("BurnoutRiskScore", ascending=False)
    st.dataframe(high_risk_tbl, use_container_width=True, hide_index=True)


# ==========================================================================
# MODULE 3 — Role & Career Stage Analysis
# ==========================================================================

st.divider()
st.markdown('<div class="section-header">Module 3 · Role & Career Stage Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Engagement patterns across job roles, job levels, and tenure</div>', unsafe_allow_html=True)

row3c1, row3c2 = st.columns(2)

with row3c1:
    role_eng = fdf.groupby("JobRole").agg(
        AvgEngagement=("EngagementIndex", "mean"), Count=("EngagementIndex", "size")
    ).reset_index().sort_values("AvgEngagement", ascending=True)
    fig_role = px.bar(
        role_eng, x="AvgEngagement", y="JobRole", orientation="h",
        color="AvgEngagement", color_continuous_scale="RdYlGn",
        title="Average Engagement Index by Job Role",
        hover_data={"Count": True},
    )
    fig_role.update_layout(height=420, margin=dict(t=50, b=10, l=10, r=10), coloraxis_showscale=False)
    st.plotly_chart(fig_role, use_container_width=True)

with row3c2:
    level_eng = fdf.groupby("JobLevel").agg(
        AvgEngagement=("EngagementIndex", "mean"), AvgBurnout=("BurnoutRiskScore", "mean")
    ).reset_index()
    fig_level = go.Figure()
    fig_level.add_trace(go.Bar(x=level_eng["JobLevel"], y=level_eng["AvgEngagement"],
                                name="Avg Engagement", marker_color=PAN_ACCENT))
    fig_level.add_trace(go.Scatter(x=level_eng["JobLevel"], y=level_eng["AvgBurnout"],
                                    name="Avg Burnout Risk", yaxis="y2",
                                    mode="lines+markers", line=dict(color="#1a1a2e", width=3)))
    fig_level.update_layout(
        title="Engagement vs. Burnout Risk by Job Level",
        xaxis=dict(title="Job Level", dtick=1),
        yaxis=dict(title="Avg Engagement Index"),
        yaxis2=dict(title="Avg Burnout Risk", overlaying="y", side="right"),
        height=420, margin=dict(t=50, b=10, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_level, use_container_width=True)

st.markdown("##### Tenure vs. Engagement Trend")
tenure_trend = fdf.groupby("YearsAtCompany").agg(
    AvgEngagement=("EngagementIndex", "mean"), Count=("EngagementIndex", "size")
).reset_index().sort_values("YearsAtCompany")

fig_tenure = px.scatter(
    tenure_trend, x="YearsAtCompany", y="AvgEngagement", size="Count",
    color="AvgEngagement", color_continuous_scale="RdYlGn",
    title="Average Engagement Index by Years at Company",
)

# Manual linear trend line (numpy polyfit) — avoids a statsmodels dependency
if len(tenure_trend) > 2:
    coeffs = np.polyfit(tenure_trend["YearsAtCompany"], tenure_trend["AvgEngagement"], deg=1)
    trend_y = np.polyval(coeffs, tenure_trend["YearsAtCompany"])
    fig_tenure.add_trace(go.Scatter(
        x=tenure_trend["YearsAtCompany"], y=trend_y, mode="lines",
        name="Linear Trend", line=dict(color="#1a1a2e", width=2, dash="dash"),
    ))

fig_tenure.update_layout(height=400, margin=dict(t=50, b=10, l=10, r=10),
                          xaxis_title="Years at Company", yaxis_title="Avg. Engagement Index")
st.plotly_chart(fig_tenure, use_container_width=True)

st.markdown("##### Engagement by Role & Career Stage (Bubble Matrix)")
role_level = fdf.groupby(["JobRole", "JobLevel"]).agg(
    AvgEngagement=("EngagementIndex", "mean"), Count=("EngagementIndex", "size")
).reset_index()
fig_bubble = px.scatter(
    role_level, x="JobLevel", y="JobRole", size="Count", color="AvgEngagement",
    color_continuous_scale="RdYlGn", size_max=40,
    title="Engagement Intensity Across Roles and Job Levels",
)
fig_bubble.update_layout(height=440, margin=dict(t=50, b=10, l=10, r=10), xaxis=dict(dtick=1))
st.plotly_chart(fig_bubble, use_container_width=True)


# ==========================================================================
# MODULE 4 — Manager Action Panel
# ==========================================================================

st.divider()
st.markdown('<div class="section-header">Module 4 · Manager Action Panel</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Automated low-engagement alerts and priority intervention areas for HR</div>', unsafe_allow_html=True)

# Priority intervention logic: low engagement + medium/high burnout risk
fdf["PriorityFlag"] = np.where(
    (fdf["EngagementTier"] == "Low") & (fdf["BurnoutRiskLevel"].isin(["Medium", "High"])),
    "🔴 Urgent",
    np.where(
        (fdf["EngagementTier"] == "Low") | (fdf["BurnoutRiskLevel"] == "High"),
        "🟠 Watch",
        "🟢 Stable",
    ),
)

m4c1, m4c2, m4c3 = st.columns(3)
n_urgent = (fdf["PriorityFlag"] == "🔴 Urgent").sum()
n_watch = (fdf["PriorityFlag"] == "🟠 Watch").sum()
n_stable = (fdf["PriorityFlag"] == "🟢 Stable").sum()

m4c1.metric("🔴 Urgent Intervention", f"{n_urgent}")
m4c2.metric("🟠 Watchlist", f"{n_watch}")
m4c3.metric("🟢 Stable", f"{n_stable}")

st.markdown("##### Manager-Level Risk Summary")
manager_summary = fdf.groupby("ManagerName").agg(
    TeamSize=("EmployeeID", "size"),
    AvgEngagement=("EngagementIndex", "mean"),
    AvgBurnoutRisk=("BurnoutRiskScore", "mean"),
    UrgentCount=("PriorityFlag", lambda s: (s == "🔴 Urgent").sum()),
    WatchCount=("PriorityFlag", lambda s: (s == "🟠 Watch").sum()),
).reset_index().sort_values(["UrgentCount", "AvgBurnoutRisk"], ascending=False)

manager_summary["AvgEngagement"] = manager_summary["AvgEngagement"].round(1)
manager_summary["AvgBurnoutRisk"] = manager_summary["AvgBurnoutRisk"].round(1)

fig_mgr = px.bar(
    manager_summary.head(10), x="ManagerName", y=["UrgentCount", "WatchCount"],
    barmode="stack", color_discrete_map={"UrgentCount": "#C62828", "WatchCount": "#F9A825"},
    title="Top Managers by Employees Needing Attention",
    labels={"value": "Employee Count", "ManagerName": "Manager", "variable": "Flag"},
)
fig_mgr.update_layout(height=380, margin=dict(t=50, b=10, l=10, r=10))
st.plotly_chart(fig_mgr, use_container_width=True)

st.dataframe(
    manager_summary.rename(columns={
        "ManagerName": "Manager", "TeamSize": "Team Size",
        "AvgEngagement": "Avg. Engagement", "AvgBurnoutRisk": "Avg. Burnout Risk",
        "UrgentCount": "🔴 Urgent", "WatchCount": "🟠 Watch",
    }),
    use_container_width=True, hide_index=True,
)

st.markdown("##### Automated Alerts")
urgent_employees = fdf[fdf["PriorityFlag"] == "🔴 Urgent"].sort_values("BurnoutRiskScore", ascending=False)

if urgent_employees.empty:
    st.success("No employees currently meet the urgent intervention criteria in this view.")
else:
    st.markdown(f"**{len(urgent_employees)} employee(s)** flagged for urgent HR/manager follow-up "
                f"(Low Engagement **and** Medium/High Burnout Risk):")
    for _, r in urgent_employees.head(8).iterrows():
        st.markdown(
            f"""<div class="alert-card">
            <b>{r['EmployeeID']}</b> — {r['JobRole']} ({r['Department']}) · Manager: {r['ManagerName']}<br>
            Engagement Index: <b>{r['EngagementIndex']}</b> | Burnout Risk: <b>{r['BurnoutRiskScore']}</b> ({r['BurnoutRiskLevel']})
            | OverTime: {r['OverTime']} | WLB: {r['WorkLifeBalance']} | Tenure: {r['YearsAtCompany']} yrs
            </div>""",
            unsafe_allow_html=True,
        )
    if len(urgent_employees) > 8:
        st.caption(f"...and {len(urgent_employees) - 8} more. See full export below.")

    csv_export = urgent_employees[
        ["EmployeeID", "Department", "JobRole", "ManagerName", "EngagementIndex",
         "BurnoutRiskScore", "BurnoutRiskLevel", "OverTime", "WorkLifeBalance", "YearsAtCompany"]
    ].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Export Urgent Alert List (CSV)", data=csv_export,
        file_name="urgent_intervention_alerts.csv", mime="text/csv",
    )

st.divider()
st.caption(
    "Engagement Index, Burnout Risk Score, and Workload Stress Indicator are composite "
    "diagnostic metrics engineered from self-reported ordinal survey scales (1-4) and "
    "operational HR fields. Intended for directional HR decision support, not individual "
    "performance evaluation."
)
