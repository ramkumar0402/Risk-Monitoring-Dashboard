# 🛡️ Operational Risk Monitoring Dashboard

Interactive web application for operational risk monitoring, 
predictive analytics, and automated stakeholder reporting.

## Features

- **Executive Dashboard**: Real-time KPIs, risk distribution, 
  severity breakdown, and monthly trends
- **Risk Analysis**: Heatmaps, root cause analysis, 
  regional risk profiling
- **Predictive Modeling**: ML classification (Random Forest, 
  Gradient Boosting, Logistic Regression) to predict 
  high-risk events
- **Trend Forecasting**: Time-series analysis with moving 
  averages and linear projection
- **Data Quality**: Validation, lineage tracking, 
  source identification, completeness scoring
- **Report Generator**: Automated summary reports saved for 
  Power Automate distribution

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Web App | Python, Streamlit |
| Data Analysis | Pandas, NumPy |
| Visualization | Plotly |
| Machine Learning | Scikit-learn |
| Automation | Power Automate |
| Version Control | Git / GitLab |
| CI/CD | GitLab CI |

## Quick Start

```bash
# Clone repository
git clone https://gitlab.com/ramkumar/risk-monitoring-dashboard.git
cd risk-monitoring-dashboard

# Install dependencies
pip install -r requirements.txt

# Generate sample data
python data/generate_data.py

# Run application
streamlit run app.py