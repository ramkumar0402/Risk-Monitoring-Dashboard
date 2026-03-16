"""
Unit tests for predictive modeling module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import pytest
from model import prepare_features, train_risk_classifier, forecast_risk_trend
from data.generate_data import generate_operational_risk_data


@pytest.fixture
def sample_data():
    """Generate sample data for testing."""
    return generate_operational_risk_data(500)


def test_data_generation(sample_data):
    """Test that data generation produces valid dataset."""
    assert len(sample_data) == 500
    assert 'risk_score' in sample_data.columns
    assert 'high_risk_flag' in sample_data.columns
    assert sample_data['risk_score'].between(0, 100).all()


def test_prepare_features(sample_data):
    """Test feature preparation."""
    X, y, features = prepare_features(sample_data)
    assert len(X) == len(sample_data)
    assert len(y) == len(sample_data)
    assert len(features) > 0
    assert X.isnull().sum().sum() == 0


def test_train_classifier(sample_data):
    """Test model training."""
    model, metrics, importance, test_data = train_risk_classifier(
        sample_data, 'random_forest'
    )
    assert model is not None
    assert metrics['accuracy'] > 50
    assert metrics['f1_score'] > 0
    assert len(importance) > 0


def test_all_model_types(sample_data):
    """Test all model types train successfully."""
    for model_type in ['random_forest', 'gradient_boosting',
                       'logistic_regression']:
        model, metrics, _, _ = train_risk_classifier(
            sample_data, model_type
        )
        assert metrics['accuracy'] > 40, \
            f"{model_type} accuracy too low: {metrics['accuracy']}"


def test_forecast(sample_data):
    """Test trend forecasting."""
    result = forecast_risk_trend(sample_data, periods=30)
    assert result is not None
    assert 'trend_direction' in result
    assert len(result['forecast']) == 30
    assert result['trend_direction'] in \
        ['Increasing', 'Decreasing', 'Stable']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])