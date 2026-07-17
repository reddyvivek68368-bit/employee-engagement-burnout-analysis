# Employee Engagement, Satisfaction, and Burnout Diagnostic Analysis
### Palo Alto Networks — HR Analytics Dashboard

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs out of the box with an auto-generated synthetic HR dataset
(1,500 employees). To use your own data, upload a CSV via the sidebar
uploader — it should ideally contain columns such as:

Age, Attrition, BusinessTravel, Department, DistanceFromHome,
EnvironmentSatisfaction, JobInvolvement, JobLevel, JobRole,
JobSatisfaction, OverTime, RelationshipSatisfaction,
WorkLifeBalance, YearsAtCompany, YearsInCurrentRole

Missing columns are auto-filled with sane defaults, and missing/invalid
values are cleaned automatically (see `data_pipeline.py`).

## Files

- `app.py` — Streamlit dashboard (4 modules + sidebar filters)
- `data_pipeline.py` — data validation, cleaning, and metric engineering
  (Engagement Index, Burnout Risk Score, Workload Stress Indicator)
- `requirements.txt` — Python dependencies
