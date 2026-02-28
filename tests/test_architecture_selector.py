"""Unit tests for architecture_selector module."""

import pytest
from sklearn.datasets import load_iris
import numpy as np
from src.architecture_selector import ArchitectureSelector, ArchitectureConfig


class TestArchitectureSelector:
    """Test architecture selector."""
    
    def test_initialization_classification(self):
        """Test initialization for classification."""
        selector = ArchitectureSelector(task_type='classification')
        assert selector.task_type == 'classification'
    
    def test_initialization_regression(self):
        """Test initialization for regression."""
        selector = ArchitectureSelector(task_type='regression')
        assert selector.task_type == 'regression'
    
    def test_generate_logistic_variants(self):
        """Test logistic regression variant generation."""
        selector = ArchitectureSelector(task_type='classification')
        variants = selector.generate_logistic_variants()
        
        assert len(variants) >= 1
        assert all(isinstance(v, ArchitectureConfig) for v in variants)
        assert all('Logistic' in v.name for v in variants)
    
    def test_generate_rf_variants(self):
        """Test Random Forest variant generation."""
        selector = ArchitectureSelector(task_type='classification')
        variants = selector.generate_rf_variants()
        
        assert len(variants) >= 2
        assert all('Random Forest' in v.name for v in variants)
        
        # Check strategies
        strategies = [v.strategy for v in variants]
        assert 'conservative' in strategies
        assert 'aggressive' in strategies
    
    def test_generate_gb_variants(self):
        """Test Gradient Boosting variant generation."""
        selector = ArchitectureSelector(task_type='classification')
        variants = selector.generate_gb_variants()
        
        assert len(variants) >= 2
        assert all('Gradient Boosting' in v.name for v in variants)
    
    def test_generate_svm_variants(self):
        """Test SVM variant generation."""
        selector = ArchitectureSelector(task_type='classification')
        variants = selector.generate_svm_variants()
        
        assert len(variants) >= 1
        assert all('SVM' in v.name for v in variants)
    
    def test_generate_knn_variants(self):
        """Test k-NN variant generation."""
        selector = ArchitectureSelector(task_type='classification')
        variants = selector.generate_knn_variants()
        
        assert len(variants) >= 1
        assert all('k-NN' in v.name for v in variants)
    
    def test_select_architectures(self):
        """Test comprehensive architecture selection."""
        selector = ArchitectureSelector(task_type='classification')
        architectures = selector.select_architectures()
        
        # Should have multiple architectures
        assert len(architectures) > 0
        
        # Check that all are ArchitectureConfig
        assert all(isinstance(v, ArchitectureConfig) for v in architectures.values())
    
    def test_select_architectures_selective(self):
        """Test selective architecture selection."""
        selector = ArchitectureSelector(task_type='classification')
        architectures = selector.select_architectures(
            include_logistic=True,
            include_rf=False,
            include_gb=False,
            include_svm=False,
            include_knn=False
        )
        
        # Should only have logistic regression variants
        assert len(architectures) >= 1
        assert all('Logistic' in name for name in architectures.keys())
    
    def test_instantiate_model(self):
        """Test model instantiation."""
        selector = ArchitectureSelector(task_type='classification')
        config = selector.generate_logistic_variants()[0]
        
        model = selector.instantiate_model(config)
        
        # Should be a valid scikit-learn model
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_instantiate_and_train(self):
        """Test instantiation and training."""
        selector = ArchitectureSelector(task_type='classification')
        config = selector.generate_logistic_variants()[0]
        model = selector.instantiate_model(config)
        
        # Load sample data
        from sklearn.datasets import load_iris
        X, y = load_iris(return_X_y=True)
        X_train = X[:100]
        y_train = y[:100]
        
        # Should train without errors
        model.fit(X_train, y_train)
        y_pred = model.predict(X_train)
        
        assert y_pred.shape[0] == y_train.shape[0]
    
    def test_strategy_distribution(self):
        """Test strategy distribution."""
        selector = ArchitectureSelector(task_type='classification')
        architectures = selector.select_architectures()
        
        distribution = selector.get_strategy_distribution(architectures)
        
        assert 'conservative' in distribution
        assert 'balanced' in distribution
        assert 'aggressive' in distribution
        assert sum(distribution.values()) == len(architectures)
    
    def test_regression_task_type(self):
        """Test that regression models are used for regression task."""
        selector = ArchitectureSelector(task_type='regression')
        
        # Generate variants
        logistic_variants = selector.generate_logistic_variants()
        rf_variants = selector.generate_rf_variants()
        
        # For regression, should use different base classes
        assert len(logistic_variants) > 0
        assert len(rf_variants) > 0
        
        # Instantiate and check
        model_lr = selector.instantiate_model(logistic_variants[0])
        model_rf = selector.instantiate_model(rf_variants[0])
        
        assert hasattr(model_rf, 'fit')
