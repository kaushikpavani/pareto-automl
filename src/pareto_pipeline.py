"""
Pareto AutoML Pipeline.

End-to-end pipeline for multi-objective AutoML:
1. Load and profile dataset
2. Generate candidate architectures
3. Train all models
4. Evaluate on multiple objectives
5. Extract Pareto frontier
6. Analyze trade-offs with agentic reasoning
7. Generate recommendations
8. Visualize results
"""

from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, r2_score, accuracy_score

from .objectives import ObjectiveComputer, ObjectiveMetrics
from .architecture_selector import ArchitectureSelector
from .pareto_checker import ParetoDominanceChecker, ParetoSolution
from .agentic_reasoner import AgenticReasoner, ProblemAssessment


@dataclass
class TrainingResult:
    """Result of training a single model."""
    model_name: str
    model: any
    accuracy: float
    training_time: float
    metrics: ObjectiveMetrics


class ParetoAutoMLPipeline:
    """
    End-to-end multi-objective AutoML pipeline.
    
    Orchestrates:
    1. Architecture generation
    2. Model training
    3. Objective computation
    4. Frontier extraction
    5. Agentic reasoning
    6. Recommendations
    """

    def __init__(self, task_type: str = 'classification', random_state: int = 42):
        """
        Initialize pipeline.
        
        Args:
            task_type: 'classification' or 'regression'
            random_state: Random seed
        """
        self.task_type = task_type
        self.random_state = random_state
        self.training_results: List[TrainingResult] = []
        self.pareto_frontier: List[ParetoSolution] = []
        self.objective_computer = ObjectiveComputer()
        self.architecture_selector = ArchitectureSelector(task_type)
        self.pareto_checker = ParetoDominanceChecker()
        self.agentic_reasoner = AgenticReasoner()

    def train_models(
        self,
        X_train,
        X_test,
        y_train,
        y_test
    ) -> Dict[str, TrainingResult]:
        """
        Train all candidate architectures.
        
        Args:
            X_train, X_test: Feature matrices
            y_train, y_test: Target vectors
            
        Returns:
            Dict mapping model name to TrainingResult
        """
        architectures = self.architecture_selector.select_architectures()
        results = {}
        
        for model_name, config in architectures.items():
            try:
                # Instantiate model
                model = self.architecture_selector.instantiate_model(config)
                
                # Train
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                
                # Evaluate on test set
                y_pred = model.predict(X_test)
                
                if self.task_type == 'classification':
                    accuracy = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                else:
                    accuracy = r2_score(y_test, y_pred)
                
                # Compute objectives
                metrics = self.objective_computer.compute_objectives(
                    accuracy=accuracy,
                    model=model,
                    n_features=X_train.shape[1],
                    training_time_sec=training_time,
                    model_type=self._get_model_type(model_name)
                )
                
                result = TrainingResult(
                    model_name=model_name,
                    model=model,
                    accuracy=accuracy,
                    training_time=training_time,
                    metrics=metrics
                )
                
                results[model_name] = result
                self.training_results.append(result)
                
                print(f"✓ {model_name}: F1={accuracy:.3f}, Time={training_time:.2f}s")
            
            except Exception as e:
                print(f"✗ {model_name}: {type(e).__name__}: {str(e)[:50]}")
        
        return results

    def _get_model_type(self, model_name: str) -> str:
        """Extract model type from model name for latency estimation."""
        name_lower = model_name.lower()
        if 'logistic' in name_lower:
            return 'logistic'
        elif 'gradient boosting' in name_lower:
            return 'gb'
        elif 'random forest' in name_lower:
            return 'rf'
        elif 'svm' in name_lower:
            return 'svm'
        elif 'k-nn' in name_lower or 'knn' in name_lower:
            return 'knn'
        else:
            return 'rf'

    def extract_frontier(self) -> List[ParetoSolution]:
        """
        Extract Pareto frontier from training results.
        
        Returns:
            List of ParetoSolution objects
        """
        solutions = {
            result.model_name: result.metrics
            for result in self.training_results
        }
        
        self.pareto_frontier = self.pareto_checker.extract_frontier(solutions)
        return self.pareto_frontier

    def analyze_trade_offs(self) -> Dict:
        """
        Analyze trade-offs on the frontier.
        
        Returns:
            Trade-off analysis metrics
        """
        return self.pareto_checker.trade_off_analysis(self.pareto_frontier)

    def reason_about_objectives(
        self,
        n_samples: int,
        n_features: int,
        class_balance: Optional[float] = None,
        feature_correlation: float = 0.3,
        problem_domain: str = 'general'
    ) -> Dict:
        """
        Run agentic reasoning on the frontier.
        
        Args:
            n_samples: Dataset size
            n_features: Number of features
            class_balance: Imbalance ratio (classification only)
            feature_correlation: Mean feature correlation
            problem_domain: Problem type for weight assignment
            
        Returns:
            Reasoning output with recommendations
        """
        # Create problem assessment
        assessment = self.agentic_reasoner.assess_problem(
            task_type=self.task_type,
            n_samples=n_samples,
            n_features=n_features,
            class_balance=class_balance,
            feature_correlation=feature_correlation
        )
        
        # Run reasoning
        reasoning = self.agentic_reasoner.reason_about_objectives(
            assessment=assessment,
            pareto_solutions=self.pareto_frontier,
            problem_domain=problem_domain
        )
        
        return {
            'assessment': assessment,
            'weights': reasoning.objective_weights,
            'reasoning_steps': reasoning.reasoning_steps,
            'recommendations': reasoning.recommendations,
            'knee_models': reasoning.recommended_knee_models,
            'deployment_scenarios': reasoning.deployment_scenarios
        }

    def get_frontier_summary(self) -> str:
        """
        Generate human-readable summary of Pareto frontier.
        
        Returns:
            Formatted text summary
        """
        lines = [
            f"\n{'='*80}",
            f"PARETO FRONTIER SUMMARY ({len(self.pareto_frontier)} models)",
            f"{'='*80}\n"
        ]
        
        for sol in self.pareto_frontier:
            lines.append(f"Rank {sol.rank}: {sol.name}")
            lines.append(f"  Accuracy:      {sol.metrics.accuracy:.3f}")
            lines.append(f"  Latency:       {sol.metrics.latency:.3f}")
            lines.append(f"  Complexity:    {sol.metrics.complexity:.3f}")
            lines.append(f"  Training Time: {sol.metrics.training_time:.3f}")
            lines.append(f"  Hypervolume:   {sol.hypervolume:.4f}")
            lines.append("")
        
        return "\n".join(lines)

    def get_reasoning_summary(self, reasoning: Dict) -> str:
        """
        Generate human-readable summary of agentic reasoning.
        
        Args:
            reasoning: Output from reason_about_objectives
            
        Returns:
            Formatted text summary
        """
        lines = [
            f"\n{'='*80}",
            f"AGENTIC MULTI-OBJECTIVE REASONING",
            f"{'='*80}\n"
        ]
        
        # Problem assessment
        lines.append("PROBLEM ASSESSMENT:")
        lines.append(str(reasoning['assessment']))
        
        # Reasoning steps
        lines.append("\n" + "="*80)
        lines.append("REASONING PROCESS:")
        lines.append("="*80)
        for step in reasoning['reasoning_steps']:
            lines.append(f"• {step}")
        
        # Recommendations
        lines.append("\n" + "="*80)
        lines.append("RECOMMENDATIONS:")
        lines.append("="*80)
        for rec in reasoning['recommendations']:
            lines.append(f"• {rec}")
        
        # Deployment scenarios
        lines.append("\n" + "="*80)
        lines.append("DEPLOYMENT SCENARIOS:")
        lines.append("="*80)
        for scenario, model in reasoning['deployment_scenarios'].items():
            lines.append(f"• {scenario:25s} → {model}")
        
        return "\n".join(lines)
