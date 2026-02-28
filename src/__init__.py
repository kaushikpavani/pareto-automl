"""
Pareto-optimal Multi-Objective AutoML System.

A framework for automated machine learning with explicit multi-objective optimization.

Modules:
- objectives: Objective definitions and normalization
- pareto_checker: Pareto dominance and frontier extraction
- agentic_reasoner: Multi-objective agentic reasoning
- architecture_selector: Model architecture generation
- pareto_pipeline: End-to-end AutoML pipeline
- frontier_analyzer: Visualization and analysis
"""

__version__ = "1.0.0"
__author__ = "Kaushik Pavani"

from .objectives import ObjectiveComputer, ObjectiveWeights, ObjectiveMetrics
from .pareto_checker import ParetoDominanceChecker, ParetoSolution
from .agentic_reasoner import AgenticReasoner
from .architecture_selector import ArchitectureSelector
from .pareto_pipeline import ParetoAutoMLPipeline
from .frontier_analyzer import FrontierAnalyzer

__all__ = [
    'ObjectiveComputer',
    'ObjectiveWeights',
    'ObjectiveMetrics',
    'ParetoDominanceChecker',
    'ParetoSolution',
    'AgenticReasoner',
    'ArchitectureSelector',
    'ParetoAutoMLPipeline',
    'FrontierAnalyzer'
]
