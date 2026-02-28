"""
Architecture selector for multi-objective exploration.

This module generates diverse model architectures that target different
points on the Pareto frontier:
- Conservative: Simple, fast, interpretable
- Balanced: Moderate complexity, good accuracy
- Aggressive: Complex, high accuracy
- LatencyOptimized: Minimum inference time
"""

from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


@dataclass
class ArchitectureConfig:
    """Configuration for a model architecture."""
    name: str                  # Model name
    model_class: Any           # Scikit-learn model class
    hyperparams: Dict[str, Any]  # Hyperparameter dict
    strategy: str              # 'conservative', 'balanced', 'aggressive', 'latency'


class ArchitectureSelector:
    """
    Generate diverse model architectures for Pareto exploration.
    
    Generates architectures along multiple trade-off strategies:
    - Accuracy-focused: Aggressive hyperparameters
    - Latency-focused: Minimal complexity
    - Complexity-focused: Simple, interpretable models
    - Balanced: Middle ground
    """

    def __init__(self, task_type: str = 'classification'):
        """
        Initialize architecture selector.
        
        Args:
            task_type: 'classification' or 'regression'
        """
        self.task_type = task_type

    def generate_logistic_variants(self) -> List[ArchitectureConfig]:
        """
        Generate logistic regression variants.
        
        Logistic regression is always simple and fast.
        Vary: regularization strength (C), solver
        """
        if self.task_type == 'classification':
            variants = [
                ArchitectureConfig(
                    name="Logistic Regression (L2, Strong)",
                    model_class=LogisticRegression,
                    hyperparams={'C': 0.1, 'penalty': 'l2', 'max_iter': 1000, 'random_state': 42},
                    strategy='conservative'
                ),
                ArchitectureConfig(
                    name="Logistic Regression (L2, Weak)",
                    model_class=LogisticRegression,
                    hyperparams={'C': 10.0, 'penalty': 'l2', 'max_iter': 1000, 'random_state': 42},
                    strategy='balanced'
                ),
            ]
        else:
            # For regression, use LinearRegression (no C parameter)
            variants = [
                ArchitectureConfig(
                    name="Linear Regression (Strong Regularization)",
                    model_class=LinearRegression,
                    hyperparams={'fit_intercept': True},
                    strategy='conservative'
                ),
                ArchitectureConfig(
                    name="Linear Regression (Standard)",
                    model_class=LinearRegression,
                    hyperparams={'fit_intercept': True},
                    strategy='balanced'
                ),
            ]
        return variants

    def generate_rf_variants(self) -> List[ArchitectureConfig]:
        """
        Generate Random Forest variants.
        
        Random Forest: robust ensemble, non-linear patterns.
        Vary: n_estimators, max_depth, min_samples_leaf
        
        Conservative RF: Few trees, shallow depth (fast, simple)
        Balanced RF: Moderate trees, moderate depth
        Aggressive RF: Many trees, deep trees (high accuracy, slower)
        """
        if self.task_type == 'classification':
            model_class = RandomForestClassifier
        else:
            model_class = RandomForestRegressor
        
        variants = [
            ArchitectureConfig(
                name="Random Forest (Conservative)",
                model_class=model_class,
                hyperparams={
                    'n_estimators': 10,
                    'max_depth': 5,
                    'min_samples_leaf': 10,
                    'random_state': 42,
                    'n_jobs': -1
                },
                strategy='conservative'
            ),
            ArchitectureConfig(
                name="Random Forest (Balanced)",
                model_class=model_class,
                hyperparams={
                    'n_estimators': 50,
                    'max_depth': 15,
                    'min_samples_leaf': 5,
                    'random_state': 42,
                    'n_jobs': -1
                },
                strategy='balanced'
            ),
            ArchitectureConfig(
                name="Random Forest (Aggressive)",
                model_class=model_class,
                hyperparams={
                    'n_estimators': 200,
                    'max_depth': 30,
                    'min_samples_leaf': 2,
                    'random_state': 42,
                    'n_jobs': -1
                },
                strategy='aggressive'
            ),
        ]
        return variants

    def generate_gb_variants(self) -> List[ArchitectureConfig]:
        """
        Generate Gradient Boosting variants.
        
        Gradient Boosting: Sequential learning, typically high accuracy.
        Vary: n_estimators, learning_rate, max_depth
        
        Conservative GB: Few trees, high learning rate (fast learning)
        Balanced GB: Moderate trees, moderate learning rate
        Aggressive GB: Many trees, low learning rate (high accuracy, slow)
        """
        if self.task_type == 'classification':
            model_class = GradientBoostingClassifier
        else:
            model_class = GradientBoostingRegressor
        
        variants = [
            ArchitectureConfig(
                name="Gradient Boosting (Conservative)",
                model_class=model_class,
                hyperparams={
                    'n_estimators': 10,
                    'learning_rate': 0.5,
                    'max_depth': 3,
                    'random_state': 42
                },
                strategy='conservative'
            ),
            ArchitectureConfig(
                name="Gradient Boosting (Balanced)",
                model_class=model_class,
                hyperparams={
                    'n_estimators': 100,
                    'learning_rate': 0.1,
                    'max_depth': 5,
                    'random_state': 42
                },
                strategy='balanced'
            ),
            ArchitectureConfig(
                name="Gradient Boosting (Aggressive)",
                model_class=model_class,
                hyperparams={
                    'n_estimators': 300,
                    'learning_rate': 0.01,
                    'max_depth': 8,
                    'random_state': 42
                },
                strategy='aggressive'
            ),
        ]
        return variants

    def generate_svm_variants(self) -> List[ArchitectureConfig]:
        """
        Generate SVM variants.
        
        SVM: Moderate complexity, good accuracy on medium-sized datasets.
        Vary: C (regularization), kernel
        
        Note: SVM can be slow for large datasets.
        """
        if self.task_type == 'classification':
            model_class = SVC
            params = {'kernel': 'rbf', 'random_state': 42, 'probability': True}
        else:
            model_class = SVR
            params = {'kernel': 'rbf'}
        
        variants = [
            ArchitectureConfig(
                name="SVM (Linear, Regularized)",
                model_class=model_class,
                hyperparams={**params, 'C': 1.0, 'kernel': 'linear'},
                strategy='conservative'
            ),
            ArchitectureConfig(
                name="SVM (RBF, Balanced)",
                model_class=model_class,
                hyperparams={**params, 'C': 1.0},
                strategy='balanced'
            ),
        ]
        return variants

    def generate_knn_variants(self) -> List[ArchitectureConfig]:
        """
        Generate k-Nearest Neighbors variants.
        
        k-NN: Simple, lazy learner. Fast at training, slow at inference.
        Vary: n_neighbors, weights
        
        Fewer neighbors = more complex decision boundary
        More neighbors = smoother decision boundary
        """
        if self.task_type == 'classification':
            model_class = KNeighborsClassifier
        else:
            model_class = KNeighborsRegressor
        
        variants = [
            ArchitectureConfig(
                name="k-NN (k=3, Simple)",
                model_class=model_class,
                hyperparams={'n_neighbors': 3, 'weights': 'uniform'},
                strategy='aggressive'  # Complex boundary
            ),
            ArchitectureConfig(
                name="k-NN (k=10, Balanced)",
                model_class=model_class,
                hyperparams={'n_neighbors': 10, 'weights': 'distance'},
                strategy='balanced'
            ),
        ]
        return variants

    def select_architectures(
        self,
        include_logistic: bool = True,
        include_rf: bool = True,
        include_gb: bool = True,
        include_svm: bool = True,
        include_knn: bool = True
    ) -> Dict[str, ArchitectureConfig]:
        """
        Select and return all candidate architectures.
        
        Args:
            include_logistic: Include Logistic Regression variants
            include_rf: Include Random Forest variants
            include_gb: Include Gradient Boosting variants
            include_svm: Include SVM variants
            include_knn: Include k-NN variants
            
        Returns:
            Dict mapping model name to ArchitectureConfig
        """
        architectures = {}
        
        if include_logistic:
            for config in self.generate_logistic_variants():
                architectures[config.name] = config
        
        if include_rf:
            for config in self.generate_rf_variants():
                architectures[config.name] = config
        
        if include_gb:
            for config in self.generate_gb_variants():
                architectures[config.name] = config
        
        if include_svm:
            for config in self.generate_svm_variants():
                architectures[config.name] = config
        
        if include_knn:
            for config in self.generate_knn_variants():
                architectures[config.name] = config
        
        return architectures

    def instantiate_model(self, config: ArchitectureConfig):
        """
        Instantiate a model from its configuration.
        
        Args:
            config: ArchitectureConfig
            
        Returns:
            Instantiated scikit-learn model
        """
        # Filter hyperparams for models that don't support all params
        hyperparams = config.hyperparams.copy()
        
        # Remove unsupported parameters
        if config.model_class in [SVC, SVR]:
            # SVM: remove n_jobs if present
            hyperparams.pop('n_jobs', None)
        
        if config.model_class in [KNeighborsClassifier, KNeighborsRegressor]:
            # k-NN: remove random_state
            hyperparams.pop('random_state', None)
        
        return config.model_class(**hyperparams)

    def get_strategy_distribution(self, architectures: Dict[str, ArchitectureConfig]) -> Dict[str, int]:
        """
        Count architectures by strategy.
        
        Args:
            architectures: Dict of ArchitectureConfigs
            
        Returns:
            Dict mapping strategy to count
        """
        distribution = {
            'conservative': 0,
            'balanced': 0,
            'aggressive': 0,
            'latency': 0
        }
        
        for config in architectures.values():
            distribution[config.strategy] += 1
        
        return distribution
