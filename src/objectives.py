"""
Objective definitions and normalization for multi-objective optimization.

This module defines the measurable objectives used in Pareto frontier generation:
- Accuracy (classification F1, regression R²)
- Latency (inference time, estimated from model complexity)
- Complexity (model size: parameters + tree depth)
- Training Time (wall-clock training duration)

All objectives are normalized to [0, 1] range for fair comparison.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from enum import Enum
import numpy as np


class ObjectiveType(Enum):
    """Enum for objective types."""
    ACCURACY = "accuracy"           # Higher is better
    LATENCY = "latency"             # Lower is better
    COMPLEXITY = "complexity"       # Lower is better
    TRAINING_TIME = "training_time" # Lower is better


@dataclass
class ObjectiveMetrics:
    """Container for normalized objective values."""
    accuracy: float          # [0, 1], higher is better
    latency: float           # [0, 1], lower is better (normalized)
    complexity: float        # [0, 1], lower is better (normalized)
    training_time: float     # [0, 1], lower is better (normalized)

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary representation."""
        return {
            'accuracy': self.accuracy,
            'latency': self.latency,
            'complexity': self.complexity,
            'training_time': self.training_time
        }

    def to_list(self) -> List[float]:
        """Convert to list representation."""
        return [self.accuracy, self.latency, self.complexity, self.training_time]


class ObjectiveComputer:
    """
    Computes and normalizes objectives for a trained model.
    
    Responsibilities:
    1. Extract raw metrics from trained models
    2. Estimate latency from model complexity (heuristic)
    3. Normalize all metrics to [0, 1] range
    4. Track reference ranges for later normalization
    """

    def __init__(self):
        """Initialize objective computer with reference ranges."""
        # Reference ranges for normalization (updated dynamically)
        self.accuracy_range = [0.5, 1.0]           # Min=0.5 (barely better than random), Max=1.0
        self.latency_range = [0.1, 100.0]          # Min=0.1ms (simple), Max=100ms (complex)
        self.complexity_range = [10, 1000000]      # Min=10 params (linear), Max=1M (deep ensemble)
        self.training_time_range = [0.01, 100.0]   # Min=0.01s (fast), Max=100s (slow)

    def estimate_latency_ms(self, model_type: str, n_features: int, depth: int = 1) -> float:
        """
        Estimate inference latency in milliseconds based on model type and complexity.
        
        Heuristic: Linear in model complexity
        - Logistic Regression: ~0.1ms per feature
        - Random Forest: ~1ms per tree
        - Gradient Boosting: ~2ms per estimator
        - SVM: ~0.5ms per support vector
        - k-NN: ~1ms per 100 neighbors
        
        Args:
            model_type: Type of model ('logistic', 'rf', 'gb', 'svm', 'knn')
            n_features: Number of features
            depth: Tree depth or number of estimators
            
        Returns:
            Estimated latency in milliseconds
        """
        if model_type == 'logistic':
            return 0.1 * n_features
        elif model_type == 'rf':
            # Assume 100 trees by default, adjust by depth
            return 1.0 * (depth or 100)
        elif model_type == 'gb':
            # Gradient boosting slightly slower
            return 2.0 * (depth or 100)
        elif model_type == 'svm':
            # SVM latency depends on support vectors, estimate 10% of training samples
            return 0.5 * n_features
        elif model_type == 'knn':
            # k-NN slower for inference (search through neighbors)
            return 5.0  # Fixed 5ms for k-NN
        else:
            return 1.0  # Default 1ms

    def count_parameters(self, model) -> int:
        """
        Count parameters in a trained model.
        
        Handles:
        - LogisticRegression: coef_ + intercept_
        - RandomForest/GradientBoosting: tree depth × features × estimators
        - SVM: len(support_vectors_)
        - KNeighborsClassifier: n_samples (training set size stored)
        
        Args:
            model: Trained scikit-learn model
            
        Returns:
            Parameter count
        """
        model_type = type(model).__name__
        
        try:
            if 'LogisticRegression' in model_type:
                # coef_ shape: (n_classes, n_features) + intercept_
                return model.coef_.size + model.intercept_.size
            
            elif 'RandomForest' in model_type or 'GradientBoosting' in model_type:
                # Estimate: n_estimators * avg_tree_size
                # Tree size ≈ n_features * tree depth (rough heuristic)
                n_estimators = model.n_estimators
                # Use max depth if available
                max_depth = getattr(model, 'max_depth', 10) or 10
                return n_estimators * max_depth * getattr(model, 'n_features_in_', 10)
            
            elif 'SVC' in model_type or 'SVM' in model_type:
                # SVM: number of support vectors
                return len(model.support_vectors_) if hasattr(model, 'support_vectors_') else 100
            
            elif 'KNeighbors' in model_type:
                # k-NN: stores entire training set (n_samples × n_features)
                return getattr(model, '_fit_X', None).shape[0] if hasattr(model, '_fit_X') else 100
            
            else:
                return 100  # Default estimate
        
        except Exception as e:
            print(f"Warning: Could not count parameters for {model_type}: {e}")
            return 100

    def compute_objectives(
        self,
        accuracy: float,
        model,
        n_features: int,
        training_time_sec: float,
        model_type: str = 'rf'
    ) -> ObjectiveMetrics:
        """
        Compute and normalize objectives for a model.
        
        Args:
            accuracy: F1 score (classification) or R² (regression), [0, 1]
            model: Trained scikit-learn model
            n_features: Number of input features
            training_time_sec: Training time in seconds
            model_type: Type of model for latency estimation
            
        Returns:
            ObjectiveMetrics with normalized values [0, 1]
        """
        # Raw metrics
        raw_accuracy = accuracy
        raw_latency = self.estimate_latency_ms(model_type, n_features)
        raw_complexity = self.count_parameters(model)
        raw_training_time = training_time_sec
        
        # Normalize to [0, 1] range
        # For "minimization" objectives, normalize as: 1 - (x - min) / (max - min)
        # For "maximization" objectives, normalize as: (x - min) / (max - min)
        
        norm_accuracy = np.clip((raw_accuracy - self.accuracy_range[0]) / 
                               (self.accuracy_range[1] - self.accuracy_range[0]), 0, 1)
        
        # Latency: lower is better, so invert
        norm_latency = 1 - np.clip((raw_latency - self.latency_range[0]) / 
                                  (self.latency_range[1] - self.latency_range[0]), 0, 1)
        
        # Complexity: lower is better, so invert
        norm_complexity = 1 - np.clip((raw_complexity - self.complexity_range[0]) / 
                                     (self.complexity_range[1] - self.complexity_range[0]), 0, 1)
        
        # Training time: lower is better, so invert
        norm_training_time = 1 - np.clip((raw_training_time - self.training_time_range[0]) / 
                                        (self.training_time_range[1] - self.training_time_range[0]), 0, 1)
        
        return ObjectiveMetrics(
            accuracy=norm_accuracy,
            latency=norm_latency,
            complexity=norm_complexity,
            training_time=norm_training_time
        )

    def update_ranges(self, raw_metrics: Dict[str, float]) -> None:
        """
        Update reference ranges dynamically based on observed data.
        
        Args:
            raw_metrics: Dict with 'accuracy', 'latency', 'complexity', 'training_time' keys
        """
        if 'accuracy' in raw_metrics:
            self.accuracy_range[1] = max(self.accuracy_range[1], raw_metrics['accuracy'])
            self.accuracy_range[0] = min(self.accuracy_range[0], raw_metrics['accuracy'])
        
        if 'latency' in raw_metrics:
            self.latency_range[1] = max(self.latency_range[1], raw_metrics['latency'])
        
        if 'complexity' in raw_metrics:
            self.complexity_range[1] = max(self.complexity_range[1], raw_metrics['complexity'])
        
        if 'training_time' in raw_metrics:
            self.training_time_range[1] = max(self.training_time_range[1], raw_metrics['training_time'])


class ObjectiveWeights:
    """
    Container for weighted objectives based on problem characteristics.
    
    Weights are derived from dataset properties and optimization goals.
    Example: Fraud detection may weight accuracy=0.7, latency=0.2, complexity=0.1
    """

    def __init__(
        self,
        accuracy: float = 0.4,
        latency: float = 0.3,
        complexity: float = 0.2,
        training_time: float = 0.1
    ):
        """
        Initialize objective weights.
        
        Args:
            accuracy: Weight for accuracy (typically 0.3-0.7)
            latency: Weight for latency (0.1-0.5)
            complexity: Weight for complexity/interpretability (0.1-0.3)
            training_time: Weight for training speed (0.05-0.2)
            
        Note: Weights don't need to sum to 1 (normalized in weighted_score)
        """
        weights = np.array([accuracy, latency, complexity, training_time])
        # Normalize weights to sum to 1
        self.weights = weights / weights.sum()
        self.accuracy_weight = self.weights[0]
        self.latency_weight = self.weights[1]
        self.complexity_weight = self.weights[2]
        self.training_time_weight = self.weights[3]

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'accuracy': self.accuracy_weight,
            'latency': self.latency_weight,
            'complexity': self.complexity_weight,
            'training_time': self.training_time_weight
        }

    def weighted_score(self, metrics: ObjectiveMetrics) -> float:
        """
        Compute weighted aggregate score.
        
        Args:
            metrics: ObjectiveMetrics with normalized values [0, 1]
            
        Returns:
            Weighted score [0, 1]
        """
        return (
            self.accuracy_weight * metrics.accuracy +
            self.latency_weight * metrics.latency +
            self.complexity_weight * metrics.complexity +
            self.training_time_weight * metrics.training_time
        )
