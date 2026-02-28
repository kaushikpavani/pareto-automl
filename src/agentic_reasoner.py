"""
Agentic multi-objective reasoning for AutoML.

This module implements a reasoning agent that:
1. Analyzes dataset characteristics and objectives
2. Assigns weights to objectives based on problem type
3. Identifies sweet spots on Pareto frontier (knee points)
4. Generates deployment recommendations

The agent reasons like an ML practitioner:
- "This is fraud detection → accuracy is critical"
- "Real-time requirements → latency matters"
- "Compliance needs → interpretability (low complexity) required"
- "Quick iteration → training speed important"
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from .objectives import ObjectiveWeights
from .pareto_checker import ParetoSolution


@dataclass
class ProblemAssessment:
    """Analysis of the problem domain."""
    task_type: str                     # 'classification' or 'regression'
    n_samples: int                     # Dataset size
    n_features: int                    # Feature dimensionality
    class_balance: Optional[float]     # Imbalance ratio (for classification)
    feature_correlation: float         # Mean feature correlation
    
    def __str__(self) -> str:
        """Human-readable problem assessment."""
        lines = [
            f"Task type: {self.task_type}",
            f"Dataset size: {self.n_samples} samples, {self.n_features} features",
        ]
        if self.class_balance is not None:
            lines.append(f"Class balance: {self.class_balance:.2f} (imbalance ratio)")
        lines.append(f"Feature correlation: {self.feature_correlation:.2f}")
        return "\n".join(lines)


@dataclass
class ReasoningOutput:
    """Output from multi-objective reasoning agent."""
    assessment: ProblemAssessment
    objective_weights: ObjectiveWeights
    reasoning_steps: List[str]
    recommendations: List[str]
    recommended_knee_models: List[str]
    deployment_scenarios: Dict[str, str]


class AgenticReasoner:
    """
    Multi-objective reasoning agent for AutoML.
    
    Analyzes dataset characteristics and generates objective weights
    and deployment recommendations through structured reasoning.
    """

    def __init__(self):
        """Initialize the reasoning agent."""
        self.reasoning_transcript = []

    def assess_problem(
        self,
        task_type: str,
        n_samples: int,
        n_features: int,
        class_balance: Optional[float] = None,
        feature_correlation: float = 0.3
    ) -> ProblemAssessment:
        """
        Create problem assessment based on dataset characteristics.
        
        Args:
            task_type: 'classification' or 'regression'
            n_samples: Number of samples
            n_features: Number of features
            class_balance: Imbalance ratio (for classification)
            feature_correlation: Mean absolute correlation
            
        Returns:
            ProblemAssessment object
        """
        return ProblemAssessment(
            task_type=task_type,
            n_samples=n_samples,
            n_features=n_features,
            class_balance=class_balance,
            feature_correlation=feature_correlation
        )

    def assign_weights(
        self,
        assessment: ProblemAssessment,
        problem_domain: str = 'general'
    ) -> ObjectiveWeights:
        """
        Assign objective weights based on problem characteristics.
        
        Rules:
        1. **Classification with imbalance**: Accuracy weight += 0.15
        2. **High dimensionality** (n_features > 50): Complexity weight += 0.1
        3. **Small dataset** (n_samples < 1000): Complexity weight += 0.1 (simpler better)
        4. **Large dataset** (n_samples > 10000): Latency weight += 0.1 (speed matters)
        5. **Domain-specific rules**:
           - Fraud detection: accuracy=0.65, latency=0.20, complexity=0.10, training=0.05
           - Time-series: latency=0.30, accuracy=0.40, complexity=0.20, training=0.10
           - Compliance/Medical: complexity=0.30, accuracy=0.50, latency=0.15, training=0.05
           - Fast iteration: training=0.20, accuracy=0.50, latency=0.15, complexity=0.15
        
        Args:
            assessment: ProblemAssessment
            problem_domain: 'fraud', 'timeseries', 'compliance', 'fast_iteration', 'general'
            
        Returns:
            ObjectiveWeights
        """
        self.reasoning_transcript.clear()
        
        # Base weights (general case)
        accuracy = 0.40
        latency = 0.30
        complexity = 0.20
        training_time = 0.10
        
        self.reasoning_transcript.append(
            f"Base weights: accuracy={accuracy}, latency={latency}, "
            f"complexity={complexity}, training_time={training_time}"
        )
        
        # Domain-specific adjustments
        if problem_domain == 'fraud':
            # Fraud detection: accuracy critical, latency important (real-time), interpretability (compliance)
            accuracy = 0.65
            latency = 0.20
            complexity = 0.10
            training_time = 0.05
            self.reasoning_transcript.append(
                "Domain: Fraud Detection → Accuracy critical (0.65), real-time latency (0.20), "
                "interpretability secondary (0.10)"
            )
        
        elif problem_domain == 'timeseries':
            # Time-series: latency critical, accuracy important, training speed matters
            accuracy = 0.40
            latency = 0.30
            complexity = 0.20
            training_time = 0.10
            self.reasoning_transcript.append(
                "Domain: Time-series → Balanced latency (0.30) and accuracy (0.40), "
                "complexity moderate (0.20)"
            )
        
        elif problem_domain == 'compliance':
            # Compliance/Medical: interpretability critical, accuracy paramount
            accuracy = 0.50
            latency = 0.15
            complexity = 0.30
            training_time = 0.05
            self.reasoning_transcript.append(
                "Domain: Compliance/Medical → High accuracy (0.50), interpretability "
                "critical (0.30, low complexity), real-time not required (0.15)"
            )
        
        elif problem_domain == 'fast_iteration':
            # Fast iteration: quick training, reasonable accuracy, flexibility
            accuracy = 0.50
            latency = 0.15
            complexity = 0.15
            training_time = 0.20
            self.reasoning_transcript.append(
                "Domain: Fast Iteration → Training speed critical (0.20), "
                "accuracy important (0.50), flexibility valued (lower complexity)"
            )
        
        else:
            # 'general' case, use base weights
            self.reasoning_transcript.append("Domain: General (balanced objectives)")
        
        # Dataset-specific adjustments
        if assessment.task_type == 'classification' and assessment.class_balance is not None:
            if assessment.class_balance > 10:  # Severe imbalance
                accuracy += 0.10
                self.reasoning_transcript.append(
                    f"Severe class imbalance ({assessment.class_balance:.1f}:1) → "
                    f"Increase accuracy weight (+0.10)"
                )
        
        if assessment.n_features > 50:
            # High dimensionality: prefer simpler models
            complexity += 0.10
            latency -= 0.05
            self.reasoning_transcript.append(
                f"High dimensionality ({assessment.n_features} features) → "
                f"Prefer simpler models (complexity +0.10, latency -0.05)"
            )
        
        if assessment.n_samples < 1000:
            # Small dataset: avoid overfitting (prefer simple models)
            complexity += 0.10
            accuracy -= 0.05
            self.reasoning_transcript.append(
                f"Small dataset ({assessment.n_samples} samples) → "
                f"Prefer simple models to avoid overfitting (complexity +0.10)"
            )
        
        elif assessment.n_samples > 10000:
            # Large dataset: can use complex models, latency matters for serving
            latency += 0.10
            accuracy -= 0.05
            self.reasoning_transcript.append(
                f"Large dataset ({assessment.n_samples} samples) → "
                f"Latency critical for serving (latency +0.10)"
            )
        
        if assessment.feature_correlation > 0.7:
            # High collinearity: prefer simpler models
            complexity += 0.05
            self.reasoning_transcript.append(
                f"High feature correlation ({assessment.feature_correlation:.2f}) → "
                f"Avoid overfitting (complexity +0.05)"
            )
        
        # Normalize weights
        total = accuracy + latency + complexity + training_time
        accuracy /= total
        latency /= total
        complexity /= total
        training_time /= total
        
        weights = ObjectiveWeights(
            accuracy=accuracy,
            latency=latency,
            complexity=complexity,
            training_time=training_time
        )
        
        self.reasoning_transcript.append(
            f"\nFinal weights: accuracy={weights.accuracy_weight:.2f}, "
            f"latency={weights.latency_weight:.2f}, complexity={weights.complexity_weight:.2f}, "
            f"training_time={weights.training_time_weight:.2f}"
        )
        
        return weights

    def recommend_models(
        self,
        pareto_solutions: List[ParetoSolution],
        weights: ObjectiveWeights,
        knee_points: List[ParetoSolution]
    ) -> Tuple[List[str], Dict[str, str]]:
        """
        Generate model recommendations based on Pareto frontier.
        
        Recommends:
        1. Weighted best: Model with highest weighted score
        2. Accuracy-focused: Best pure accuracy model
        3. Latency-optimized: Fastest model on frontier
        4. Complexity-optimized: Simplest model on frontier
        5. Balanced (knee): Sweet-spot models from knee points
        
        Args:
            pareto_solutions: List of all Pareto-optimal solutions
            weights: Objective weights for this problem
            knee_points: Knee points (sweet-spot solutions)
            
        Returns:
            (recommended_models: list of model names,
             deployment_scenarios: dict mapping scenario to model)
        """
        recommendations = []
        scenarios = {}
        
        if not pareto_solutions:
            return [], {}
        
        # Compute weighted scores
        scored_solutions = []
        for sol in pareto_solutions:
            score = weights.weighted_score(sol.metrics)
            scored_solutions.append((sol, score))
        
        scored_solutions.sort(key=lambda x: x[1], reverse=True)
        
        # Recommendation 1: Weighted best overall
        best_solution = scored_solutions[0][0]
        recommendations.append(f"**Overall Best (Weighted)**: {best_solution.name}")
        scenarios['overall_best'] = best_solution.name
        
        self.reasoning_transcript.append(
            f"\nRecommendations:\n1. Overall Best: {best_solution.name} "
            f"(weighted score: {scored_solutions[0][1]:.3f})"
        )
        
        # Recommendation 2: Accuracy-focused
        accuracy_best = max(pareto_solutions, key=lambda x: x.metrics.accuracy)
        recommendations.append(f"**Accuracy-Focused**: {accuracy_best.name}")
        scenarios['accuracy_focused'] = accuracy_best.name
        self.reasoning_transcript.append(f"2. Accuracy-Focused: {accuracy_best.name}")
        
        # Recommendation 3: Latency-optimized
        latency_best = max(pareto_solutions, key=lambda x: x.metrics.latency)
        recommendations.append(f"**Fast Inference**: {latency_best.name}")
        scenarios['fast_inference'] = latency_best.name
        self.reasoning_transcript.append(f"3. Fast Inference: {latency_best.name}")
        
        # Recommendation 4: Simplicity-optimized
        complexity_best = max(pareto_solutions, key=lambda x: x.metrics.complexity)
        recommendations.append(f"**Most Interpretable**: {complexity_best.name}")
        scenarios['interpretable'] = complexity_best.name
        self.reasoning_transcript.append(f"4. Most Interpretable: {complexity_best.name}")
        
        # Recommendation 5: Balanced (from knee points)
        if knee_points:
            for i, knee in enumerate(knee_points):
                name = f"Balanced Option {i+1}" if len(knee_points) > 1 else "Balanced"
                recommendations.append(f"**{name}**: {knee.name}")
                scenarios[f'balanced_{i+1}'] = knee.name
                self.reasoning_transcript.append(f"5.{i+1} {name}: {knee.name}")
        
        return recommendations, scenarios

    def generate_reasoning_text(self) -> str:
        """Get the full reasoning transcript as text."""
        return "\n".join(self.reasoning_transcript)

    def reason_about_objectives(
        self,
        assessment: ProblemAssessment,
        pareto_solutions: List[ParetoSolution],
        problem_domain: str = 'general'
    ) -> ReasoningOutput:
        """
        Full end-to-end reasoning pipeline.
        
        Args:
            assessment: Problem assessment
            pareto_solutions: Pareto-optimal models
            problem_domain: Domain for weight assignment
            
        Returns:
            ReasoningOutput with full analysis
        """
        # Step 1: Assign weights based on problem
        weights = self.assign_weights(assessment, problem_domain)
        
        # Step 2: Identify knee points (sweet spots)
        from .pareto_checker import ParetoDominanceChecker
        checker = ParetoDominanceChecker()
        knee_points = checker.find_knee_points(pareto_solutions)
        
        # Step 3: Generate recommendations
        recs, scenarios = self.recommend_models(pareto_solutions, weights, knee_points)
        
        return ReasoningOutput(
            assessment=assessment,
            objective_weights=weights,
            reasoning_steps=self.reasoning_transcript.copy(),
            recommendations=recs,
            recommended_knee_models=[k.name for k in knee_points],
            deployment_scenarios=scenarios
        )
