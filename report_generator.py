"""
Report Generator Module
Generates summary reports for stakeholder distribution.
Reports saved to /reports folder for Power Automate pickup.
"""

import pandas as pd
import os
from datetime import datetime
from config import REPORTS_DIR, REPORT_COLUMNS, RISK_THRESHOLDS


def generate_summary_report(df, report_name=None):
    """
    Generate comprehensive risk summary report as CSV.
    Saved to reports/ folder for Power Automate automated distribution.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if report_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_name = f'risk_summary_report_{timestamp}.csv'

    # Executive Summary Statistics
    summary_stats = {
        'Report Generated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Total Risk Events': len(df),
        'High Risk Events': len(
            df[df['risk_score'] >= RISK_THRESHOLDS['high']]
        ) if 'risk_score' in df.columns else 'N/A',
        'Critical Events': len(
            df[df['risk_score'] >= RISK_THRESHOLDS['critical']]
        ) if 'risk_score' in df.columns else 'N/A',
        'Average Risk Score': round(
            df['risk_score'].mean(), 2
        ) if 'risk_score' in df.columns else 'N/A',
        'Total Net Loss (USD)': round(
            df['net_loss_usd'].sum(), 2
        ) if 'net_loss_usd' in df.columns else 'N/A',
        'Open Events': len(
            df[df['status'] == 'Open']
        ) if 'status' in df.columns else 'N/A',
        'Escalated Events': len(
            df[df['escalated'] == True]
        ) if 'escalated' in df.columns else 'N/A',
    }

    summary_df = pd.DataFrame(
        list(summary_stats.items()),
        columns=['Metric', 'Value']
    )

    # Category breakdown
    if 'risk_category' in df.columns:
        category_summary = df.groupby('risk_category').agg(
            event_count=('event_id', 'count'),
            avg_risk_score=('risk_score', 'mean'),
            total_loss=('net_loss_usd', 'sum')
        ).round(2).reset_index()
    else:
        category_summary = pd.DataFrame()

    # High risk events detail
    if 'risk_score' in df.columns:
        available_cols = [c for c in REPORT_COLUMNS if c in df.columns]
        high_risk_detail = df[
            df['risk_score'] >= RISK_THRESHOLDS['high']
        ][available_cols].sort_values('risk_score', ascending=False)
    else:
        high_risk_detail = pd.DataFrame()

    # Save report
    report_path = os.path.join(REPORTS_DIR, report_name)

    with open(report_path, 'w') as f:
        f.write("=== OPERATIONAL RISK SUMMARY REPORT ===\n\n")
        summary_df.to_csv(f, index=False)
        f.write("\n\n=== RISK CATEGORY BREAKDOWN ===\n\n")
        category_summary.to_csv(f, index=False)
        f.write("\n\n=== HIGH RISK EVENTS DETAIL ===\n\n")
        high_risk_detail.to_csv(f, index=False)

    return report_path, summary_stats, category_summary, high_risk_detail


def generate_filtered_report(df, filters_applied):
    """
    Generate report based on user-applied filters.
    For ad-hoc stakeholder reporting needs.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_name = f'filtered_risk_report_{timestamp}.csv'

    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(REPORTS_DIR, report_name)

    # Add metadata
    metadata = pd.DataFrame({
        'Filter': list(filters_applied.keys()),
        'Value': list(filters_applied.values())
    })

    with open(report_path, 'w') as f:
        f.write("=== FILTERED RISK REPORT ===\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Records: {len(df)}\n\n")
        f.write("=== FILTERS APPLIED ===\n")
        metadata.to_csv(f, index=False)
        f.write("\n\n=== DATA ===\n")
        df.to_csv(f, index=False)

    return report_path


def get_report_as_csv(df):
    """
    Return filtered dataframe as downloadable CSV string.
    """
    return df.to_csv(index=False).encode('utf-8')