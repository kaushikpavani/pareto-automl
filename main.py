#!/usr/bin/env python3
"""
Multi-Objective Agentic AutoML: End-to-End Demo

This script demonstrates the complete Pareto AutoML pipeline:
1. Load dataset
2. Train diverse model architectures
3. Extract Pareto frontier
4. Run agentic multi-objective reasoning
5. Generate recommendations and deployment guide
6. Visualize frontier

Usage:
    python main.py [--dataset iris|wine|digits|diabetes] [--domain fraud|general]
"""

import argparse
from pathlib import Path
from sklearn.datasets import load_iris, load_wine, load_digits, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

from src.pareto_pipeline import ParetoAutoMLPipeline
from src.frontier_analyzer import FrontierAnalyzer


def load_dataset(dataset_name: str, test_size: float = 0.2, random_state: int = 42):
    """
    Load a dataset from sklearn.
    
    Args:
        dataset_name: 'iris', 'wine', 'digits', or 'diabetes'
        test_size: Test set fraction
        random_state: Random seed
        
    Returns:
        (X_train, X_test, y_train, y_test, task_type, n_features, class_balance)
    """
    print(f"\n📊 Loading dataset: {dataset_name}")
    
    if dataset_name == 'iris':
        data = load_iris()
        task_type = 'classification'
    elif dataset_name == 'wine':
        data = load_wine()
        task_type = 'classification'
    elif dataset_name == 'digits':
        data = load_digits()
        task_type = 'classification'
    elif dataset_name == 'diabetes':
        data = load_diabetes()
        task_type = 'regression'
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    X, y = data.data, data.target
    
    # Print dataset info
    print(f"  • Shape: {X.shape} (samples × features)")
    print(f"  • Task: {task_type}")
    print(f"  • Classes/targets: {len(np.unique(y))}")
    
    # Compute class balance (for classification)
    class_balance = None
    if task_type == 'classification':
        unique, counts = np.unique(y, return_counts=True)
        min_count = counts.min()
        max_count = counts.max()
        class_balance = max_count / min_count
        print(f"  • Class balance ratio: {class_balance:.2f}:1")
    
    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Compute feature correlation
    corr_matrix = np.corrcoef(X.T)
    mean_corr = np.mean(np.abs(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]))
    print(f"  • Mean feature correlation: {mean_corr:.3f}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"  • Train/test split: {len(X_train)}/{len(X_test)}")
    
    return X_train, X_test, y_train, y_test, task_type, X.shape[1], class_balance, mean_corr


def main():
    """Main pipeline."""
    parser = argparse.ArgumentParser(
        description='Multi-Objective Agentic AutoML: Pareto Frontier Exploration'
    )
    parser.add_argument(
        '--dataset',
        choices=['iris', 'wine', 'digits', 'diabetes'],
        default='iris',
        help='Dataset to use (default: iris)'
    )
    parser.add_argument(
        '--domain',
        choices=['fraud', 'timeseries', 'compliance', 'fast_iteration', 'general'],
        default='general',
        help='Problem domain for weight assignment (default: general)'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("🚀 MULTI-OBJECTIVE AGENTIC AutoML: PARETO FRONTIER EXPLORER")
    print("="*80)
    
    # Load dataset
    X_train, X_test, y_train, y_test, task_type, n_features, class_balance, mean_corr = load_dataset(
        args.dataset
    )
    
    # Initialize pipeline
    print(f"\n🔧 Initializing {task_type.upper()} pipeline...")
    pipeline = ParetoAutoMLPipeline(task_type=task_type)
    
    # Train all models
    print(f"\n🏋️ Training {len(pipeline.architecture_selector.select_architectures())} model architectures...")
    results = pipeline.train_models(X_train, X_test, y_train, y_test)
    print(f"✓ Trained {len(results)} models successfully")
    
    # Extract Pareto frontier
    print(f"\n📈 Extracting Pareto frontier...")
    frontier = pipeline.extract_frontier()
    print(f"✓ Found {len(frontier)} Pareto-optimal models")
    
    # Print frontier summary
    print(pipeline.get_frontier_summary())
    
    # Analyze trade-offs
    print("\n" + "="*80)
    print("TRADE-OFF ANALYSIS")
    print("="*80)
    trade_off = pipeline.analyze_trade_offs()
    print(f"Frontier size: {trade_off['frontier_size']}")
    print(f"Spread by objective:")
    for obj, spread in trade_off['spread_by_objective'].items():
        print(f"  • {obj:15s}: {spread:.4f}")
    print(f"Coverage: {trade_off['coverage']:.4f}")
    print(f"Avg distance between models: {trade_off['avg_distance_between_points']:.4f}")
    
    # Run agentic reasoning
    print(f"\n🤖 Running agentic multi-objective reasoning (domain={args.domain})...")
    reasoning = pipeline.reason_about_objectives(
        n_samples=X_train.shape[0],
        n_features=n_features,
        class_balance=class_balance,
        feature_correlation=mean_corr,
        problem_domain=args.domain
    )
    
    # Print reasoning summary
    print(pipeline.get_reasoning_summary(reasoning))
    
    # Visualize frontier
    print(f"\n📊 Generating frontier visualization...")
    FrontierAnalyzer.visualize_frontier(frontier, output_path='pareto_frontier.png')
    
    # Create comparison table
    print(f"\n📋 Creating comparison table...")
    FrontierAnalyzer.create_comparison_table(frontier, output_path='frontier_comparison.csv')
    
    # Generate deployment guide
    print(f"\n📖 Generating deployment guide...")
    deployment_guide = FrontierAnalyzer.get_deployment_guide(frontier, reasoning)
    print(deployment_guide)
    
    # Save reasoning log
    reasoning_log = pipeline.agentic_reasoner.generate_reasoning_text()
    with open('reasoning_log.txt', 'w') as f:
        f.write(reasoning_log)
    print(f"✓ Reasoning log saved to reasoning_log.txt")
    
    # Summary
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE")
    print("="*80)
    print(f"Results saved to:")
    print(f"  • pareto_frontier.png (visualization)")
    print(f"  • frontier_comparison.csv (model comparison table)")
    print(f"  • reasoning_log.txt (agentic reasoning transcript)")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
