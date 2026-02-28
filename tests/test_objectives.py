"""Unit tests for objectives module."""

import pytest
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.objectives import (
    ObjectiveMetrics, ObjectiveComputer, ObjectiveWeights, ObjectiveType
)


class TestObjectiveMetrics:
    """Test ObjectiveMetrics dataclass."""
    
    def test_creation(self):
        """Test creating ObjectiveMetrics."""
        metrics = ObjectiveMetrics(accuracy=0.8, latency=0.5, complexity=0.3, training_time=0.2)
        assert metrics.accuracy == 0.8
        assert metrics.latency == 0.5
    
    def test_to_dict(self):
        """Test conversion to dict."""
        metrics = ObjectiveMetrics(accuracy=0.8, latency=0.5, complexity=0.3, training_time=0.2)
        d = metrics.to_dict()
        assert d['accuracy'] == 0.8
        assert len(d) == 4
    
    def test_to_list(self):
        """Test conversion to list."""
        metrics = ObjectiveMetrics(accuracy=0.8, latency=0.5, complexity=0.3, training_time=0.2)
        lst = metrics.to_list()
        assert lst[0] == 0.8
        assert len(lst) == 4


class TestObjectiveComputer:
    """Test ObjectiveComputer."""
    
    def test_initialization(self):
        """Test ObjectiveComputer init."""
        computer = ObjectiveComputer()
        assert computer.accuracy_range[0] == 0.5
        assert computer.accuracy_range[1] == 1.0
    
    def test_latency_estimation(self):
        """Test latency estimation for different models."""
        computer = ObjectiveComputer()
        
        lat_logistic = computer.estimate_latency_ms('logistic', n_features=5)
        lat_rf = computer.estimate_latency_ms('rf', n_features=5, depth=100)
        
        # Logistic regression should be fast
        assert lat_logistic > 0
        assert lat_rf > 0
        # RF with 100 trees should be slower than logistic
        assert lat_rf > lat_logistic
    
    def test_parameter_counting(self):
        """Test parameter counting."""
        computer = ObjectiveComputer()
        
        # Create a simple logistic regression
        X = np.random.randn(10, 5)
        y = np.random.randint(0, 2, 10)
        model = LogisticRegression()
        model.fit(X, y)
        
        count = computer.count_parameters(model)
        assert count > 0
    
    def test_compute_objectives(self):
        """Test objective computation."""
        computer = ObjectiveComputer()
        
        X = np.random.randn(10, 5)
        y = np.random.randint(0, 2, 10)
        model = LogisticRegression()
        model.fit(X, y)
        
        metrics = computer.compute_objectives(
            accuracy=0.85,
            model=model,
            n_features=5,
            training_time_sec=0.5,
            model_type='logistic'
        )
        
        assert 0 <= metrics.accuracy <= 1
        assert 0 <= metrics.latency <= 1
        assert 0 <= metrics.complexity <= 1
        assert 0 <= metrics.training_time <= 1
    
    def test_normalization_bounds(self):
        """Test that objectives are properly normalized to [0, 1]."""
        computer = ObjectiveComputer()
        
        X = np.random.randn(10, 5)
        y = np.random.randint(0, 2, 10)
        model = LogisticRegression()
        model.fit(X, y)
        
        # Test extreme accuracies
        metrics_low = computer.compute_objectives(0.5, model, 5, 0.1, 'logistic')
        metrics_high = computer.compute_objectives(0.99, model, 5, 0.1, 'logistic')
        
        # High accuracy should have higher accuracy metric
        assert metrics_high.accuracy >= metrics_low.accuracy


class TestObjectiveWeights:
    """Test ObjectiveWeights."""
    
    def test_initialization(self):
        """Test weights initialization."""
        weights = ObjectiveWeights(accuracy=0.5, latency=0.3, complexity=0.1, training_time=0.1)
        
        # Check that weights sum to 1
        total = weights.accuracy_weight + weights.latency_weight + weights.complexity_weight + weights.training_time_weight
        assert abs(total - 1.0) < 1e-6
    
    def test_weighted_score(self):
        """Test weighted score computation."""
        weights = ObjectiveWeights(accuracy=0.5, latency=0.3, complexity=0.1, training_time=0.1)
        metrics = ObjectiveMetrics(accuracy=0.8, latency=0.6, complexity=0.4, training_time=0.3)
        
        score = weights.weighted_score(metrics)
        
        # Score should be between 0 and 1
        assert 0 <= score <= 1
        
        # Expected: 0.8 * (0.5/1.0) + 0.6 * (0.3/1.0) + 0.4 * (0.1/1.0) + 0.3 * (0.1/1.0)
        expected = (0.8 * weights.accuracy_weight + 
                   0.6 * weights.latency_weight + 
                   0.4 * weights.complexity_weight + 
                   0.3 * weights.training_time_weight)
        assert abs(score - expected) < 1e-6
    
    def test_to_dict(self):
        """Test conversion to dict."""
        weights = ObjectiveWeights(accuracy=0.4, latency=0.3, complexity=0.2, training_time=0.1)
        d = weights.to_dict()
        
        assert 'accuracy' in d
        assert len(d) == 4
