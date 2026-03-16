"""
Data Extraction Module
Extracts and consolidates data from multiple sources
into a unified risk view.
"""

import pandas as pd
import os
from config import PRIMARY_DATA, EXTERNAL_DATA, DATA_DIR


def extract_primary_risk_data(filepath=None):
    """
    Extract operational risk event data from primary internal source.
    """
    if filepath is None:
        filepath = PRIMARY_DATA

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Primary data not found at {filepath}. "
            f"Run 'python data/generate_data.py' first."
        )

    df = pd.read_csv(filepath, parse_dates=['event_date'])

    # Data validation
    required_cols = [
        'event_id', 'event_date', 'risk_category',
        'business_unit', 'risk_score'
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def extract_external_risk_data(filepath=None):
    """
    Extract risk scores from external/third-party source.
    Simulates data extraction from external databases and vendors.
    """
    if filepath is None:
        filepath = EXTERNAL_DATA

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"External data not found at {filepath}. "
            f"Run 'python data/generate_data.py' first."
        )

    df = pd.read_csv(filepath)
    return df


def extract_from_uploaded_file(uploaded_file):
    """
    Extract data from user-uploaded CSV file.
    Supports self-service data exploration.
    """
    try:
        df = pd.read_csv(uploaded_file)

        # Parse date columns automatically
        for col in df.columns:
            if 'date' in col.lower():
                try:
                    df[col] = pd.to_datetime(df[col])
                except (ValueError, TypeError):
                    pass

        return df, None
    except Exception as e:
        return None, str(e)


def validate_data_quality(df):
    """
    Validate data quality and return quality metrics.
    Checks for nulls, duplicates, and data integrity issues.
    """
    total_records = len(df)
    quality_report = {
        'total_records': total_records,
        'duplicate_records': df.duplicated().sum(),
        'columns_with_nulls': {},
        'null_percentage': {},
        'data_completeness': 0,
        'quality_score': 0
    }

    for col in df.columns:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            quality_report['columns_with_nulls'][col] = null_count
            quality_report['null_percentage'][col] = round(
                (null_count / total_records) * 100, 2
            )

    total_cells = total_records * len(df.columns)
    total_nulls = df.isnull().sum().sum()
    quality_report['data_completeness'] = round(
        ((total_cells - total_nulls) / total_cells) * 100, 2
    )

    # Quality score: penalize for nulls and duplicates
    null_penalty = (total_nulls / total_cells) * 50
    dup_penalty = (quality_report['duplicate_records'] / total_records) * 30
    quality_report['quality_score'] = round(
        max(0, 100 - null_penalty - dup_penalty), 1
    )

    return quality_report


def create_unified_risk_view(risk_df, external_df=None):
    """
    Integrate data from multiple sources into a unified risk view.
    Demonstrates data extraction from multiple sources
    consolidated into single analytical dataset.
    """
    # Enrich primary data with derived features
    unified = risk_df.copy()

    # Time-based features
    if 'event_date' in unified.columns:
        unified['year'] = unified['event_date'].dt.year
        unified['month'] = unified['event_date'].dt.month
        unified['quarter'] = unified['event_date'].dt.quarter
        unified['day_of_week'] = unified['event_date'].dt.day_name()

    # Loss categorization
    if 'net_loss_usd' in unified.columns:
        unified['loss_bracket'] = pd.cut(
            unified['net_loss_usd'],
            bins=[0, 1000, 10000, 100000, 1000000, float('inf')],
            labels=['<1K', '1K-10K', '10K-100K', '100K-1M', '>1M']
        )

    # Risk tier
    if 'risk_score' in unified.columns:
        unified['risk_tier'] = pd.cut(
            unified['risk_score'],
            bins=[0, 30, 50, 65, 80, 100],
            labels=['Very Low', 'Low', 'Medium', 'High', 'Critical']
        )

    # Summary stats from external data (if available)
    if external_df is not None and 'country' in external_df.columns:
        country_risk = external_df.groupby('country').agg(
            avg_credit_score=('credit_score', 'mean'),
            total_violations=('compliance_violations', 'sum'),
            flagged_entities=('regulatory_flag', 'sum')
        ).reset_index()
        country_risk.columns = [
            'region', 'avg_ext_credit_score',
            'ext_total_violations', 'ext_flagged_entities'
        ]

        # Map external country names to internal region names
        region_map = {
            'UK': 'UK', 'US': 'US', 'Germany': 'Europe',
            'India': 'India', 'Singapore': 'Asia Pacific',
            'Japan': 'Asia Pacific'
        }
        country_risk['region'] = country_risk['region'].map(region_map)
        country_risk = country_risk.groupby('region').mean().reset_index()

        if 'region' in unified.columns:
            unified = unified.merge(country_risk, on='region', how='left')

    return unified