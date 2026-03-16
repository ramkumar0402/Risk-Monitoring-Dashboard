"""
Generate realistic operational risk datasets.
Simulates internal risk events and external risk scores
from multiple sources for data extraction demonstration.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_operational_risk_data(n_records=2000):
    """
    Generate primary operational risk event dataset.
    Simulates risk events logged by different business units.
    """
    np.random.seed(42)

    # Date range: last 2 years
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=np.random.randint(0, 730))
             for _ in range(n_records)]

    risk_categories = [
        'Internal Fraud', 'External Fraud', 'Employment Practices',
        'Clients Products & Business Practices', 'Damage to Physical Assets',
        'Business Disruption & System Failures',
        'Execution Delivery & Process Management'
    ]

    business_units = [
        'Retail Banking', 'Corporate Banking', 'Investment Banking',
        'Wealth Management', 'Operations & Technology'
    ]

    severity_levels = ['Low', 'Medium', 'High', 'Critical']

    regions = ['UK', 'US', 'Europe', 'Asia Pacific', 'India']

    status_options = ['Open', 'Under Review', 'Mitigated', 'Closed']

    data = {
        'event_id': [f'EVT-{str(i).zfill(5)}' for i in range(1, n_records + 1)],
        'event_date': sorted(dates),
        'risk_category': np.random.choice(risk_categories, n_records,
            p=[0.08, 0.15, 0.05, 0.20, 0.07, 0.15, 0.30]),
        'business_unit': np.random.choice(business_units, n_records,
            p=[0.25, 0.20, 0.20, 0.15, 0.20]),
        'region': np.random.choice(regions, n_records,
            p=[0.30, 0.25, 0.20, 0.10, 0.15]),
        'severity': np.random.choice(severity_levels, n_records,
            p=[0.35, 0.30, 0.25, 0.10]),
        'loss_amount_usd': np.round(
            np.random.lognormal(mean=8, sigma=2, size=n_records), 2
        ),
        'recovery_amount_usd': None,  # Will calculate below
        'control_effectiveness': np.random.choice(
            ['Effective', 'Partially Effective', 'Ineffective'],
            n_records, p=[0.50, 0.35, 0.15]
        ),
        'root_cause': np.random.choice(
            ['Process Failure', 'Human Error', 'System Failure',
             'External Event', 'Inadequate Controls'],
            n_records, p=[0.25, 0.30, 0.15, 0.15, 0.15]
        ),
        'status': np.random.choice(status_options, n_records,
            p=[0.15, 0.20, 0.30, 0.35]),
        'days_to_resolve': np.random.randint(1, 180, n_records),
        'escalated': np.random.choice([True, False], n_records,
            p=[0.25, 0.75]),
    }

    df = pd.DataFrame(data)

    # Recovery is 0-80% of loss
    df['recovery_amount_usd'] = np.round(
        df['loss_amount_usd'] * np.random.uniform(0, 0.8, n_records), 2
    )

    # Net loss
    df['net_loss_usd'] = np.round(
        df['loss_amount_usd'] - df['recovery_amount_usd'], 2
    )

    # Risk score: composite metric (0-100)
    severity_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
    control_map = {'Effective': 1, 'Partially Effective': 2, 'Ineffective': 3}

    df['severity_numeric'] = df['severity'].map(severity_map)
    df['control_numeric'] = df['control_effectiveness'].map(control_map)

    df['risk_score'] = np.clip(
        (df['severity_numeric'] * 15) +
        (df['control_numeric'] * 10) +
        (np.log1p(df['net_loss_usd']) * 2) +
        (df['escalated'].astype(int) * 10) +
        np.random.normal(0, 5, n_records),
        0, 100
    ).round(1)

    # High risk flag (target variable for prediction)
    df['high_risk_flag'] = (df['risk_score'] >= 65).astype(int)

    return df


def generate_external_risk_scores(n_records=500):
    """
    Generate secondary dataset simulating external risk intelligence.
    Demonstrates data extraction from multiple sources.
    """
    np.random.seed(99)

    entities = [f'ENTITY-{str(i).zfill(4)}' for i in range(1, n_records + 1)]

    data = {
        'entity_id': entities,
        'entity_name': [f'Organization_{i}' for i in range(1, n_records + 1)],
        'country': np.random.choice(
            ['UK', 'US', 'Germany', 'India', 'Singapore', 'Japan'],
            n_records
        ),
        'external_risk_rating': np.random.choice(
            ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC'],
            n_records, p=[0.05, 0.10, 0.20, 0.25, 0.20, 0.15, 0.05]
        ),
        'credit_score': np.random.randint(300, 850, n_records),
        'compliance_violations': np.random.poisson(2, n_records),
        'last_audit_date': [
            (datetime(2024, 1, 1) + timedelta(
                days=np.random.randint(0, 365)
            )).strftime('%Y-%m-%d')
            for _ in range(n_records)
        ],
        'regulatory_flag': np.random.choice(
            [True, False], n_records, p=[0.15, 0.85]
        ),
    }

    return pd.DataFrame(data)


if __name__ == '__main__':
    # Create data directory if not exists
    os.makedirs('data', exist_ok=True)

    # Generate and save datasets
    print("Generating operational risk data...")
    risk_df = generate_operational_risk_data(2000)
    risk_df.to_csv('data/operational_risk_data.csv', index=False)
    print(f"  Saved: {len(risk_df)} records → data/operational_risk_data.csv")

    print("Generating external risk scores...")
    external_df = generate_external_risk_scores(500)
    external_df.to_csv('data/external_risk_scores.csv', index=False)
    print(f"  Saved: {len(external_df)} records → data/external_risk_scores.csv")

    print("\nDataset generation complete!")
    print(f"\nOperational Risk Data Columns: {list(risk_df.columns)}")
    print(f"External Risk Scores Columns: {list(external_df.columns)}")