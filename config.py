"""
Configuration settings for Risk Monitoring Dashboard.
"""

import os

# App Settings
APP_TITLE = "Operational Risk Monitoring Dashboard"
APP_ICON = "🛡️"
APP_LAYOUT = "wide"

# Data Paths
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
REPORTS_DIR = os.path.join(os.path.dirname(__file__), 'reports')
PRIMARY_DATA = os.path.join(DATA_DIR, 'operational_risk_data.csv')
EXTERNAL_DATA = os.path.join(DATA_DIR, 'external_risk_scores.csv')

# Risk Thresholds
RISK_THRESHOLDS = {
    'low': 30,
    'medium': 50,
    'high': 65,
    'critical': 80
}

# Color Scheme
COLORS = {
    'primary': '#00AEEF',
    'danger': '#FF4B4B',
    'warning': '#FFA500',
    'success': '#00CC66',
    'neutral': '#808080',
    'background': '#0E1117'
}

# Severity Colors
SEVERITY_COLORS = {
    'Low': COLORS['success'],
    'Medium': COLORS['warning'],
    'High': COLORS['danger'],
    'Critical': '#8B0000'
}

# Model Settings
MODEL_PARAMS = {
    'test_size': 0.3,
    'random_state': 42,
    'n_estimators': 100
}

# Report Settings
REPORT_COLUMNS = [
    'event_id', 'event_date', 'risk_category', 'business_unit',
    'severity', 'net_loss_usd', 'risk_score', 'status'
]