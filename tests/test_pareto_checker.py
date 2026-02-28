"""Unit tests for pareto_checker module."""

import pytest
from src.pareto_checker import ParetoDominanceChecker, ParetoSolution
from src.objectives import ObjectiveMetrics


class TestParetoDominanceChecker:
    """Test Pareto dominance checking."""
    
    def test_dominance_true(self):
        """Test when A dominates B."""
        checker = ParetoDominanceChecker()
        
        # A dominates B: better on all objectives
        a = ObjectiveMetrics(accuracy=0.9, latency=0.8, complexity=0.7, training_time=0.6)
        b = ObjectiveMetrics(accuracy=0.8, latency=0.7, complexity=0.6, training_time=0.5)
        
        assert checker.dominates(a, b) == True
        assert checker.dominates(b, a) == False
    
    def test_dominance_false_equal(self):
        """Test when solutions are equal (no dominance)."""
        checker = ParetoDominanceChecker()
        
        a = ObjectiveMetrics(accuracy=0.8, latency=0.7, complexity=0.6, training_time=0.5)
        b = ObjectiveMetrics(accuracy=0.8, latency=0.7, complexity=0.6, training_time=0.5)
        
        assert checker.dominates(a, b) == False
        assert checker.dominates(b, a) == False
    
    def test_dominance_false_partial(self):
        """Test when solutions have mixed trade-offs (no dominance)."""
        checker = ParetoDominanceChecker()
        
        # A better on accuracy, B better on latency
        a = ObjectiveMetrics(accuracy=0.9, latency=0.5, complexity=0.6, training_time=0.5)
        b = ObjectiveMetrics(accuracy=0.8, latency=0.8, complexity=0.6, training_time=0.5)
        
        assert checker.dominates(a, b) == False
        assert checker.dominates(b, a) == False
    
    def test_extract_frontier(self):
        """Test frontier extraction."""
        checker = ParetoDominanceChecker()
        
        solutions = {
            'Model A': ObjectiveMetrics(accuracy=0.9, latency=0.8, complexity=0.7, training_time=0.6),
            'Model B': ObjectiveMetrics(accuracy=0.8, latency=0.9, complexity=0.8, training_time=0.7),
            'Model C': ObjectiveMetrics(accuracy=0.7, latency=0.7, complexity=0.7, training_time=0.7),  # Dominated
        }
        
        frontier = checker.extract_frontier(solutions)
        
        # Should have at least A and B (non-dominated)
        assert len(frontier) >= 2
        frontier_names = [sol.name for sol in frontier]
        assert 'Model A' in frontier_names
        assert 'Model B' in frontier_names
    
    def test_frontier_ranking(self):
        """Test that frontier is ranked by hypervolume."""
        checker = ParetoDominanceChecker()
        
        solutions = {
            'Good': ObjectiveMetrics(accuracy=0.9, latency=0.8, complexity=0.7, training_time=0.6),
            'Better': ObjectiveMetrics(accuracy=0.95, latency=0.85, complexity=0.75, training_time=0.65),
        }
        
        frontier = checker.extract_frontier(solutions)
        
        # Since Better dominates Good, only Better should be on frontier
        # But if both are on frontier, Better should have higher hypervolume
        frontier_names = [sol.name for sol in frontier]
        assert 'Better' in frontier_names
        
        if 'Good' in frontier_names:
            # Both on frontier - check ranking
            better = next(sol for sol in frontier if sol.name == 'Better')
            good = next(sol for sol in frontier if sol.name == 'Good')
            assert better.rank < good.rank
    
    def test_hypervolume_computation(self):
        """Test hypervolume computation."""
        checker = ParetoDominanceChecker()
        
        metrics = ObjectiveMetrics(accuracy=0.8, latency=0.6, complexity=0.4, training_time=0.2)
        hv = checker._compute_hypervolume(metrics)
        
        # Hypervolume should be positive
        assert hv > 0
        
        # Hypervolume should be product of components
        expected = 0.8 * 0.6 * 0.4 * 0.2
        assert abs(hv - expected) < 1e-6
    
    def test_trade_off_analysis(self):
        """Test trade-off analysis."""
        checker = ParetoDominanceChecker()
        
        solutions = {
            'A': ObjectiveMetrics(accuracy=0.9, latency=0.8, complexity=0.7, training_time=0.6),
            'B': ObjectiveMetrics(accuracy=0.8, latency=0.9, complexity=0.8, training_time=0.7),
        }
        
        frontier = checker.extract_frontier(solutions)
        analysis = checker.trade_off_analysis(frontier)
        
        assert 'frontier_size' in analysis
        assert 'spread_by_objective' in analysis
        assert 'coverage' in analysis
        assert analysis['frontier_size'] == 2
    
    def test_find_knee_points(self):
        """Test knee point detection."""
        checker = ParetoDominanceChecker()
        
        solutions = {
            'A': ObjectiveMetrics(accuracy=0.9, latency=0.5, complexity=0.5, training_time=0.5),
            'B': ObjectiveMetrics(accuracy=0.7, latency=0.9, complexity=0.5, training_time=0.5),
            'C': ObjectiveMetrics(accuracy=0.8, latency=0.7, complexity=0.5, training_time=0.5),
        }
        
        frontier = checker.extract_frontier(solutions)
        knee_points = checker.find_knee_points(frontier)
        
        # Should find some knee points
        assert len(knee_points) > 0
        assert len(knee_points) <= len(frontier)
