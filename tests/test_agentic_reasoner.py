"""Unit tests for agentic_reasoner module."""

import pytest
from src.agentic_reasoner import AgenticReasoner, ProblemAssessment
from src.pareto_checker import ParetoSolution
from src.objectives import ObjectiveMetrics


class TestProblemAssessment:
    """Test ProblemAssessment."""
    
    def test_creation(self):
        """Test creating assessment."""
        assessment = ProblemAssessment(
            task_type='classification',
            n_samples=100,
            n_features=10,
            class_balance=2.0,
            feature_correlation=0.3
        )
        assert assessment.task_type == 'classification'
        assert assessment.n_samples == 100
    
    def test_string_representation(self):
        """Test string representation."""
        assessment = ProblemAssessment(
            task_type='classification',
            n_samples=100,
            n_features=10,
            class_balance=2.0,
            feature_correlation=0.3
        )
        text = str(assessment)
        assert 'classification' in text
        assert '100' in text


class TestAgenticReasoner:
    """Test agentic reasoning."""
    
    def test_initialization(self):
        """Test reasoner initialization."""
        reasoner = AgenticReasoner()
        assert reasoner.reasoning_transcript == []
    
    def test_assess_problem(self):
        """Test problem assessment."""
        reasoner = AgenticReasoner()
        assessment = reasoner.assess_problem(
            task_type='classification',
            n_samples=1000,
            n_features=20,
            class_balance=3.0,
            feature_correlation=0.4
        )
        
        assert assessment.task_type == 'classification'
        assert assessment.n_samples == 1000
        assert assessment.n_features == 20
    
    def test_assign_weights_general(self):
        """Test weight assignment for general domain."""
        reasoner = AgenticReasoner()
        assessment = reasoner.assess_problem(
            task_type='classification',
            n_samples=500,
            n_features=10,
            class_balance=1.0
        )
        
        weights = reasoner.assign_weights(assessment, problem_domain='general')
        
        # Check that weights are valid
        assert weights.accuracy_weight > 0
        assert weights.latency_weight > 0
        assert abs(sum([weights.accuracy_weight, weights.latency_weight, 
                       weights.complexity_weight, weights.training_time_weight]) - 1.0) < 1e-6
    
    def test_assign_weights_fraud(self):
        """Test weight assignment for fraud detection domain."""
        reasoner = AgenticReasoner()
        assessment = reasoner.assess_problem(
            task_type='classification',
            n_samples=5000,
            n_features=30,
            class_balance=20.0  # Severe imbalance
        )
        
        weights = reasoner.assign_weights(assessment, problem_domain='fraud')
        
        # Fraud domain should weight accuracy heavily
        assert weights.accuracy_weight > 0.5
    
    def test_assign_weights_compliance(self):
        """Test weight assignment for compliance domain."""
        reasoner = AgenticReasoner()
        assessment = reasoner.assess_problem(
            task_type='classification',
            n_samples=200,
            n_features=5
        )
        
        weights = reasoner.assign_weights(assessment, problem_domain='compliance')
        
        # Compliance domain should weight complexity (interpretability) heavily
        assert weights.complexity_weight > 0.2
    
    def test_assign_weights_small_dataset(self):
        """Test weight assignment for small dataset."""
        reasoner = AgenticReasoner()
        assessment = reasoner.assess_problem(
            task_type='classification',
            n_samples=50,  # Small
            n_features=10
        )
        
        weights = reasoner.assign_weights(assessment, problem_domain='general')
        
        # Small dataset should prefer simpler models (higher complexity weight for simplicity)
        # This is reflected in lower accuracy weight and higher complexity weight
        assert len(reasoner.reasoning_transcript) > 0
    
    def test_recommend_models(self):
        """Test model recommendations."""
        reasoner = AgenticReasoner()
        
        # Create mock Pareto solutions
        solutions = [
            ParetoSolution(
                name='Model A',
                metrics=ObjectiveMetrics(accuracy=0.9, latency=0.8, complexity=0.7, training_time=0.6),
                rank=1,
                hypervolume=0.3,
                domination_count=2,
                dominated_by_count=0
            ),
            ParetoSolution(
                name='Model B',
                metrics=ObjectiveMetrics(accuracy=0.85, latency=0.95, complexity=0.5, training_time=0.5),
                rank=2,
                hypervolume=0.2,
                domination_count=0,
                dominated_by_count=1
            ),
        ]
        
        from src.objectives import ObjectiveWeights
        weights = ObjectiveWeights(accuracy=0.4, latency=0.3, complexity=0.2, training_time=0.1)
        
        recs, scenarios = reasoner.recommend_models(solutions, weights, solutions[:1])
        
        assert len(recs) > 0
        assert 'overall_best' in scenarios
    
    def test_reasoning_text_generation(self):
        """Test reasoning transcript generation."""
        reasoner = AgenticReasoner()
        assessment = reasoner.assess_problem(
            task_type='classification',
            n_samples=500,
            n_features=10
        )
        weights = reasoner.assign_weights(assessment, problem_domain='fraud')
        
        text = reasoner.generate_reasoning_text()
        
        assert len(text) > 0
        assert 'Fraud' in text or 'accuracy' in text.lower()
