"""
Predictive Modeling Module
Classification and trend forecasting for operational risk.
Surfaces risk patterns from structured datasets.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

from config import MODEL_PARAMS


def prepare_features(df):
    """
    Prepare feature matrix for predictive modeling.
    Encodes categorical variables and selects relevant features.
    """
    feature_cols = [
        'severity_numeric', 'control_numeric', 'net_loss_usd',
        'loss_amount_usd', 'recovery_amount_usd',
        'days_to_resolve', 'escalated'
    ]

    # Encode categoricals if numeric versions don't exist
    df_model = df.copy()

    if 'severity_numeric' not in df_model.columns:
        severity_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
        df_model['severity_numeric'] = df_model['severity'].map(severity_map)

    if 'control_numeric' not in df_model.columns:
        control_map = {
            'Effective': 1, 'Partially Effective': 2, 'Ineffective': 3
        }
        df_model['control_numeric'] = (
            df_model['control_effectiveness'].map(control_map)
        )

    # Encode additional categoricals
    le_category = LabelEncoder()
    if 'risk_category' in df_model.columns:
        df_model['risk_category_encoded'] = le_category.fit_transform(
            df_model['risk_category']
        )
        feature_cols.append('risk_category_encoded')

    le_unit = LabelEncoder()
    if 'business_unit' in df_model.columns:
        df_model['business_unit_encoded'] = le_unit.fit_transform(
            df_model['business_unit']
        )
        feature_cols.append('business_unit_encoded')

    le_cause = LabelEncoder()
    if 'root_cause' in df_model.columns:
        df_model['root_cause_encoded'] = le_cause.fit_transform(
            df_model['root_cause']
        )
        feature_cols.append('root_cause_encoded')

    # Convert boolean to int
    if 'escalated' in df_model.columns:
        df_model['escalated'] = df_model['escalated'].astype(int)

    # Filter to available columns only
    available_features = [c for c in feature_cols if c in df_model.columns]

    X = df_model[available_features].fillna(0)
    y = df_model['high_risk_flag'] if 'high_risk_flag' in df_model.columns \
        else (df_model['risk_score'] >= 65).astype(int)

    return X, y, available_features


def train_risk_classifier(df, model_type='random_forest'):
    """
    Train classification model to predict high-risk events.
    Returns model, metrics, and feature importances.
    """
    X, y, feature_names = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=MODEL_PARAMS['test_size'],
        random_state=MODEL_PARAMS['random_state'],
        stratify=y
    )

    # Model selection
    models = {
        'random_forest': RandomForestClassifier(
            n_estimators=MODEL_PARAMS['n_estimators'],
            random_state=MODEL_PARAMS['random_state'],
            max_depth=10,
            min_samples_split=5
        ),
        'gradient_boosting': GradientBoostingClassifier(
            n_estimators=MODEL_PARAMS['n_estimators'],
            random_state=MODEL_PARAMS['random_state'],
            max_depth=5,
            learning_rate=0.1
        ),
        'logistic_regression': LogisticRegression(
            random_state=MODEL_PARAMS['random_state'],
            max_iter=1000
        )
    }

    model = models.get(model_type, models['random_forest'])
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(
        model, 'predict_proba'
    ) else None

    # Metrics
    metrics = {
        'accuracy': round(accuracy_score(y_test, y_pred) * 100, 2),
        'precision': round(precision_score(y_test, y_pred) * 100, 2),
        'recall': round(recall_score(y_test, y_pred) * 100, 2),
        'f1_score': round(f1_score(y_test, y_pred) * 100, 2),
        'roc_auc': round(roc_auc_score(y_test, y_prob) * 100, 2)
            if y_prob is not None else None,
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(
            y_test, y_pred, output_dict=True
        ),
        'test_size': len(X_test),
        'train_size': len(X_train)
    }

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='f1')
    metrics['cv_f1_mean'] = round(cv_scores.mean() * 100, 2)
    metrics['cv_f1_std'] = round(cv_scores.std() * 100, 2)

    # Feature importance
    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
    else:
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': np.abs(model.coef_[0])
        }).sort_values('Importance', ascending=False)

    return model, metrics, importance_df, (X_test, y_test, y_pred)


def forecast_risk_trend(df, periods=30):
    """
    Trend forecasting: predict future risk score trends
    using moving averages and linear projection.
    """
    if 'event_date' not in df.columns or 'risk_score' not in df.columns:
        return None

    daily = df.groupby('event_date').agg(
        avg_risk_score=('risk_score', 'mean'),
        event_count=('event_id', 'count'),
        total_loss=('net_loss_usd', 'sum')
    ).reset_index()

    daily = daily.sort_values('event_date')

    # Moving averages
    daily['ma_7'] = daily['avg_risk_score'].rolling(7, min_periods=1).mean()
    daily['ma_30'] = daily['avg_risk_score'].rolling(30, min_periods=1).mean()

    # Linear trend projection
    daily['day_num'] = (
        daily['event_date'] - daily['event_date'].min()
    ).dt.days

    # Fit linear trend
    coeffs = np.polyfit(daily['day_num'], daily['avg_risk_score'], 1)

    # Forecast future dates
    last_date = daily['event_date'].max()
    last_day_num = daily['day_num'].max()

    future_dates = [
        last_date + timedelta(days=i) for i in range(1, periods + 1)
    ]
    future_day_nums = [last_day_num + i for i in range(1, periods + 1)]

    forecast_scores = np.polyval(coeffs, future_day_nums)

    forecast_df = pd.DataFrame({
        'event_date': future_dates,
        'avg_risk_score': forecast_scores,
        'type': 'Forecast'
    })

    daily['type'] = 'Actual'

    combined = pd.concat([
        daily[['event_date', 'avg_risk_score', 'type']],
        forecast_df
    ], ignore_index=True)

    trend_direction = 'Increasing' if coeffs[0] > 0.01 \
        else 'Decreasing' if coeffs[0] < -0.01 else 'Stable'

    return {
        'daily_data': daily,
        'forecast': forecast_df,
        'combined': combined,
        'trend_slope': round(coeffs[0], 4),
        'trend_direction': trend_direction,
        'forecast_avg': round(forecast_scores.mean(), 2)
    }


# Need this import at the top for forecast function
from datetime import timedelta