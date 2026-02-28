"""
Pareto dominance checking and frontier computation.

This module implements:
1. Dominance checking: Does solution A dominate solution B?
2. Frontier extraction: Find all non-dominated solutions
3. Hypervolume computation: Area dominated by solution (quality metric)
4. Knee-point detection: Best trade-off points on frontier
"""

from typing import List, Tuple, Dict, Set
from dataclasses import dataclass
import numpy as np
from .objectives import ObjectiveMetrics


@dataclass
class ParetoSolution:
    """A point on the Pareto frontier."""
    name: str                  # Model name (e.g., 'Logistic Regression')
    metrics: ObjectiveMetrics  # Objective values [0, 1]
    rank: int                  # Rank on frontier (1 = best overall)
    hypervolume: float         # Hypervolume contribution
    domination_count: int      # Number of solutions this solution dominates
    dominated_by_count: int    # Number of solutions dominating this


class ParetoDominanceChecker:
    """
    Compute Pareto frontier from set of solutions.
    
    A solution A dominates solution B if:
    - A >= B on all objectives (ALL strictly better or equal)
    - A > B on at least one objective
    
    This implements:
    - Pairwise dominance checking
    - Frontier extraction
    - Hypervolume ranking
    - Knee-point detection
    """

    def __init__(self, reference_point: Tuple[float, float, float, float] = (0, 0, 0, 0)):
        """
        Initialize Pareto checker.
        
        Args:
            reference_point: Reference point for hypervolume computation
                            Default (0, 0, 0, 0) assumes all objectives normalized to [0, 1]
        """
        self.reference_point = reference_point

    @staticmethod
    def dominates(a: ObjectiveMetrics, b: ObjectiveMetrics) -> bool:
        """
        Check if solution A dominates solution B.
        
        A dominates B if:
        - a.accuracy >= b.accuracy AND
        - a.latency >= b.latency AND  (higher latency is normalized score, so higher is better)
        - a.complexity >= b.complexity AND
        - a.training_time >= b.training_time AND
        - At least one inequality is strict (>)
        
        Args:
            a: First solution
            b: Second solution
            
        Returns:
            True if A dominates B
        """
        a_vals = a.to_list()
        b_vals = b.to_list()
        
        # Check if a >= b on all objectives
        all_geq = all(av >= bv for av, bv in zip(a_vals, b_vals))
        # Check if at least one is strictly better
        at_least_one_better = any(av > bv for av, bv in zip(a_vals, b_vals))
        
        return all_geq and at_least_one_better

    def extract_frontier(self, solutions: Dict[str, ObjectiveMetrics]) -> List[ParetoSolution]:
        """
        Extract Pareto frontier from set of solutions.
        
        Args:
            solutions: Dict mapping model name to ObjectiveMetrics
            
        Returns:
            List of ParetoSolution objects on frontier, sorted by hypervolume
        """
        names = list(solutions.keys())
        metrics_list = list(solutions.values())
        n = len(names)
        
        # Compute domination relationships
        dominates_matrix = np.zeros((n, n), dtype=bool)  # A dominates B
        for i in range(n):
            for j in range(n):
                if i != j:
                    dominates_matrix[i, j] = self.dominates(metrics_list[i], metrics_list[j])
        
        # Identify frontier: solutions not dominated by any other
        frontier_indices = []
        for j in range(n):
            is_dominated = any(dominates_matrix[i, j] for i in range(n))
            if not is_dominated:
                frontier_indices.append(j)
        
        # Create ParetoSolution objects
        pareto_solutions = []
        for idx in frontier_indices:
            domination_count = int(dominates_matrix[idx].sum())
            dominated_by_count = int(dominates_matrix[:, idx].sum())
            
            hypervolume = self._compute_hypervolume(metrics_list[idx])
            
            pareto_solutions.append(ParetoSolution(
                name=names[idx],
                metrics=metrics_list[idx],
                rank=0,  # Will assign later
                hypervolume=hypervolume,
                domination_count=domination_count,
                dominated_by_count=dominated_by_count
            ))
        
        # Sort by hypervolume (descending)
        pareto_solutions.sort(key=lambda x: x.hypervolume, reverse=True)
        
        # Assign ranks
        for i, sol in enumerate(pareto_solutions):
            sol.rank = i + 1
        
        return pareto_solutions

    def _compute_hypervolume(self, metrics: ObjectiveMetrics) -> float:
        """
        Compute hypervolume contribution for a solution.
        
        Simplified 4D hypervolume: Product of distances to reference point.
        For objectives normalized to [0, 1], hypervolume = product of objectives.
        
        Args:
            metrics: Objective values
            
        Returns:
            Hypervolume (area dominated in objective space)
        """
        vals = metrics.to_list()
        ref_vals = self.reference_point
        
        # Volume = product of (objective - reference) for all objectives
        volume = 1.0
        for val, ref in zip(vals, ref_vals):
            volume *= max(0, val - ref)
        
        return volume

    def find_knee_points(
        self,
        pareto_solutions: List[ParetoSolution],
        distance_metric: str = 'euclidean'
    ) -> List[ParetoSolution]:
        """
        Identify "knee" points on Pareto frontier.
        
        Knee points are trade-off sweet spots where a small change in one objective
        causes large change in another (maximum curvature on frontier).
        
        For 4D objectives, use projected distance to frontier line.
        
        Args:
            pareto_solutions: List of ParetoSolution from extract_frontier
            distance_metric: 'euclidean' or 'maximum'
            
        Returns:
            Subset of solutions representing knee points
        """
        if len(pareto_solutions) <= 2:
            return pareto_solutions
        
        # Convert to matrix for distance computation
        points = np.array([sol.metrics.to_list() for sol in pareto_solutions])
        
        # Compute distances to frontier line (PCA-based approximation)
        # For simplicity, compute "curvature" as sum of angle changes
        distances = []
        for i in range(len(pareto_solutions)):
            if i == 0 or i == len(pareto_solutions) - 1:
                # Endpoints have lower curvature
                distances.append(0.0)
            else:
                # Compute angle at point i between neighbors (i-1) and (i+1)
                v1 = points[i] - points[i-1]
                v2 = points[i+1] - points[i]
                
                norm1 = np.linalg.norm(v1)
                norm2 = np.linalg.norm(v2)
                
                if norm1 > 0 and norm2 > 0:
                    cos_angle = np.dot(v1, v2) / (norm1 * norm2)
                    angle = np.arccos(np.clip(cos_angle, -1, 1))
                    # Curvature = 1 - cos(angle), so high angle = high curvature
                    curvature = 1 - cos_angle
                else:
                    curvature = 0
                
                distances.append(curvature)
        
        # Find top N knee points (those with highest curvature)
        knee_indices = np.argsort(distances)[-min(3, len(pareto_solutions)):]
        knee_solutions = [pareto_solutions[i] for i in sorted(knee_indices)]
        
        return knee_solutions

    def compute_coverage(self, pareto_solutions: List[ParetoSolution]) -> float:
        """
        Compute coverage of Pareto frontier.
        
        Coverage = sum of hypervolumes / (ideal hypervolume)
        
        Args:
            pareto_solutions: List of ParetoSolution
            
        Returns:
            Coverage metric [0, 1]
        """
        if not pareto_solutions:
            return 0.0
        
        total_volume = sum(sol.hypervolume for sol in pareto_solutions)
        # Ideal hypervolume = 1.0 (perfect solution)
        ideal_volume = 1.0
        
        return min(1.0, total_volume / ideal_volume)

    def trade_off_analysis(self, pareto_solutions: List[ParetoSolution]) -> Dict[str, float]:
        """
        Analyze trade-offs across the frontier.
        
        Returns metrics about the frontier:
        - Spread: Range of values on frontier
        - Balance: How evenly objectives are represented
        - Knee coverage: How many good trade-off points
        
        Args:
            pareto_solutions: List of ParetoSolution
            
        Returns:
            Dict with trade-off analysis metrics
        """
        if not pareto_solutions:
            return {}
        
        # Extract all objective values
        all_metrics = [sol.metrics.to_list() for sol in pareto_solutions]
        all_metrics = np.array(all_metrics)
        
        # Compute spread (std dev) per objective
        spreads = np.std(all_metrics, axis=0)
        
        # Compute balance (how evenly represented)
        mean_spread = float(np.mean(spreads))
        
        # Compute hypervolume coverage
        coverage = self.compute_coverage(pareto_solutions)
        
        # Compute average distance between consecutive points
        distances = []
        for i in range(len(pareto_solutions) - 1):
            d = np.linalg.norm(all_metrics[i] - all_metrics[i+1])
            distances.append(d)
        
        avg_distance = np.mean(distances) if distances else 0.0
        
        return {
            'frontier_size': len(pareto_solutions),
            'spread_by_objective': {
                'accuracy': float(spreads[0]),
                'latency': float(spreads[1]),
                'complexity': float(spreads[2]),
                'training_time': float(spreads[3])
            },
            'mean_spread': float(mean_spread),
            'coverage': float(coverage),
            'avg_distance_between_points': float(avg_distance)
        }
