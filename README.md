# Multi-Objective Agentic AutoML: Pareto Frontier Explorer

**A framework for automated machine learning with explicit multi-objective optimization and agentic reasoning.**

## Overview

Traditional AutoML optimizes a single objective (e.g., accuracy). Real production ML systems must balance multiple, often competing objectives:

- **Accuracy** — Model performance (F1, R²)
- **Latency** — Inference time (milliseconds)
- **Complexity** — Model interpretability (parameters, tree depth)
- **Training Time** — Development velocity

This system finds the **Pareto frontier** of architectures that represent optimal trade-offs between these objectives. An **agentic reasoning component** then analyzes the frontier to generate deployment recommendations.

### Key Innovation

The system combines:
1. **Multi-objective optimization** (Pareto frontiers) — Find all non-dominated architectures
2. **Agentic reasoning** — Analyze dataset characteristics and recommend trade-off points
3. **Architecture diversity** — Generate candidate models along multiple strategies

**Result:** A clear, interpretable set of models suitable for different deployment scenarios.

## Architecture

### Components

```
┌─────────────────────────────────────────────────────────────────┐
│                    ParetoAutoMLPipeline                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  1. ArchitectureSelector                                         │
│     └─ Generates diverse model architectures                     │
│        • Conservative (simple, fast)                             │
│        • Balanced (moderate complexity)                          │
│        • Aggressive (complex, high accuracy)                     │
│                                                                   │
│  2. Training Loop                                                │
│     └─ Train all models, compute raw metrics                     │
│                                                                   │
│  3. ObjectiveComputer                                            │
│     └─ Normalize objectives to [0, 1]                           │
│        • Accuracy: higher is better                             │
│        • Latency: lower is better (estimated from complexity)   │
│        • Complexity: lower is better                            │
│        • Training Time: lower is better                         │
│                                                                   │
│  4. ParetoDominanceChecker                                       │
│     └─ Extract non-dominated solutions                           │
│        • Check pairwise dominance                               │
│        • Find frontier models                                   │
│        • Rank by hypervolume                                    │
│                                                                   │
│  5. AgenticReasoner                                              │
│     └─ Reason about trade-offs                                   │
│        • Analyze dataset characteristics                        │
│        • Assign objective weights based on domain               │
│        • Identify sweet-spot models (knee points)               │
│        • Generate deployment recommendations                    │
│                                                                   │
│  6. FrontierAnalyzer                                             │
│     └─ Visualize and report                                      │
│        • 3D frontier visualization                              │
│        • 2D trade-off curves                                    │
│        • Deployment guidance                                    │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## Models Explored

The system trains **12+ diverse architectures**:

### By Type
- **Logistic Regression** (2 variants): L2 regularization, different C values
- **Random Forest** (3 variants): Conservative (10 trees), Balanced (50), Aggressive (200)
- **Gradient Boosting** (3 variants): Sequential learning with varying depths
- **SVM** (2 variants): Linear and RBF kernels
- **k-NN** (2 variants): k=3 (complex), k=10 (smooth)

### By Strategy
- **Conservative:** Simple, interpretable, fast (for compliance/interpretability)
- **Balanced:** Moderate complexity, good accuracy (practical choice)
- **Aggressive:** Complex, high accuracy (when accuracy is paramount)

## Multi-Objective Reasoning

The system assigns objective weights based on dataset characteristics and problem domain.

### Example: Fraud Detection

```
PROBLEM ASSESSMENT:
  Task: Classification
  Samples: 5000
  Features: 30
  Class balance: 20:1 (severe imbalance)
  Feature correlation: 0.45 (moderate multicollinearity)

REASONING:
  1. Base weights: accuracy=0.40, latency=0.30, complexity=0.20, training=0.10
  2. Domain: Fraud Detection
     → Accuracy critical for fraud capture (accuracy += 0.25)
     → Real-time scoring needed (latency += 0.10)
     → Compliance requires interpretability (complexity -= 0.05)
  3. Severe imbalance (20:1) → Accuracy more important (accuracy += 0.10)
  4. High dimensionality → Prefer simpler models (complexity += 0.10)

FINAL WEIGHTS:
  accuracy=0.65, latency=0.20, complexity=0.10, training=0.05

RECOMMENDATIONS:
  1. Overall Best: Random Forest (Balanced) — Good balance of all objectives
  2. Accuracy-Focused: Gradient Boosting (Aggressive) — Maximize fraud capture
  3. Fast Inference: Logistic Regression — Real-time scoring
  4. Interpretable: SVM (Linear) — Compliance/auditing
```

## Usage

### Installation

```bash
pip install -r requirements.txt
```

### Quick Start

```python
from src.pareto_pipeline import ParetoAutoMLPipeline
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Load data
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Initialize pipeline
pipeline = ParetoAutoMLPipeline(task_type='classification')

# Train all architectures
results = pipeline.train_models(X_train, X_test, y_train, y_test)

# Extract Pareto frontier
frontier = pipeline.extract_frontier()

# Run agentic reasoning
reasoning = pipeline.reason_about_objectives(
    n_samples=X_train.shape[0],
    n_features=X_train.shape[1],
    problem_domain='general'
)

# Visualize
from src.frontier_analyzer import FrontierAnalyzer
FrontierAnalyzer.visualize_frontier(frontier)
```

### Command Line

```bash
# Run on Iris dataset with fraud detection weights
python main.py --dataset iris --domain fraud

# Run on Wine with compliance domain
python main.py --dataset wine --domain compliance

# Options:
#   --dataset: iris, wine, digits, diabetes
#   --domain: fraud, timeseries, compliance, fast_iteration, general
```

## Pareto Frontier Interpretation

### Example Output

```
PARETO FRONTIER SUMMARY (7 models)
════════════════════════════════════════════════════════════════════════════════

Rank 1: Random Forest (Balanced)
  Accuracy:      0.867
  Latency:       0.750  (fast inference)
  Complexity:    0.600  (moderate parameters)
  Training Time: 0.850  (reasonable speed)
  Hypervolume:   0.3284 (best overall trade-off)

Rank 2: Gradient Boosting (Aggressive)
  Accuracy:      0.912
  Latency:       0.450  (slower inference)
  Complexity:    0.300  (complex model)
  Training Time: 0.350  (slow training)
  Hypervolume:   0.0436 (high accuracy, many trade-offs)

Rank 3: Logistic Regression (L2, Weak)
  Accuracy:      0.755
  Latency:       0.950  (very fast)
  Complexity:    0.950  (simple)
  Training Time: 0.950  (fast training)
  Hypervolume:   0.7689 (best on simplicity)
```

### Key Metrics

- **Rank:** Position on frontier (1 = best overall trade-off)
- **Accuracy:** [0, 1], higher is better
- **Latency:** [0, 1] normalized, higher is better (faster)
- **Complexity:** [0, 1] normalized, higher is better (simpler)
- **Training Time:** [0, 1] normalized, higher is better (faster)
- **Hypervolume:** [0, 1], contribution to objective space (larger = better)

### Reading the Frontier

1. **Rank 1 models** are sweet-spot trade-offs (balanced across objectives)
2. **Extreme models** (only one objective excels) are useful for specific scenarios
3. **Hypervolume** indicates overall quality (higher = more balanced)

## Deployment Scenarios

The agentic reasoner recommends models for specific scenarios:

### Examples

**Real-Time Fraud Detection (Latency-Critical)**
```
Recommended: Logistic Regression
  • Inference: 1ms per prediction
  • Suitable for: Online scoring, high-frequency decisions
  • Trade-off: Accuracy 75% vs Speed (near real-time)
```

**Batch Fraud Investigation (Accuracy-Critical)**
```
Recommended: Gradient Boosting (Aggressive)
  • Accuracy: 91% F1
  • Suitable for: Batch processing, post-hoc analysis
  • Trade-off: 500ms inference vs 91% accuracy
```

**Compliance Auditing (Interpretability-Critical)**
```
Recommended: SVM (Linear)
  • Complexity: 95% simplicity (linear boundary)
  • Suitable for: Regulatory, explainable decisions
  • Trade-off: 80% accuracy for full interpretability
```

## Objectives

### Accuracy
- **Definition:** F1-score (classification), R² (regression)
- **Range:** [0, 1]
- **Better:** Higher values
- **Use case:** Model correctness

### Latency
- **Definition:** Estimated inference time (milliseconds per prediction)
- **Heuristic:** Based on model complexity (parameters, tree depth, etc.)
- **Range:** [0, 1] normalized
- **Better:** Lower raw time, higher normalized score
- **Use case:** Real-time requirements

### Complexity
- **Definition:** Model parameters and structure
- **Computation:** Parameter count, tree depth, feature importance variance
- **Range:** [0, 1] normalized
- **Better:** Fewer parameters, simpler (interpretability)
- **Use case:** Regulatory compliance, debugging

### Training Time
- **Definition:** Wall-clock training duration
- **Range:** [0, 1] normalized
- **Better:** Faster training
- **Use case:** Development velocity, hyperparameter iteration

## Agentic Reasoning Rules

### Weight Assignment

The reasoner adjusts weights based on:

1. **Dataset characteristics:**
   - Small dataset (n < 1000) → Prefer simpler models (↑ complexity weight)
   - Large dataset (n > 10k) → Latency matters for serving (↑ latency weight)
   - High dimensionality (p > 50) → Simpler models (↑ complexity weight)
   - Class imbalance (ratio > 5) → Accuracy critical (↑ accuracy weight)
   - High feature correlation → Regularization needed (↑ complexity weight)

2. **Problem domain:**
   - **Fraud:** accuracy=0.65, latency=0.20, complexity=0.10, training=0.05
   - **Time-series:** accuracy=0.40, latency=0.30, complexity=0.20, training=0.10
   - **Compliance:** accuracy=0.50, latency=0.15, complexity=0.30, training=0.05
   - **Fast Iteration:** accuracy=0.50, latency=0.15, complexity=0.15, training=0.20
   - **General:** accuracy=0.40, latency=0.30, complexity=0.20, training=0.10

### Knee Point Detection

Identifies sweet-spot models with maximum curvature on the frontier. These models represent the best trade-off points where small sacrifices in one objective yield large gains in others.

## Code Quality

- **Type hints:** All functions (10/10)
- **Docstrings:** Comprehensive (classes, methods, modules)
- **Error handling:** Input validation, graceful failures
- **Tests:** 30+ unit tests covering all components
- **Structure:** Clean separation of concerns
- **Dependencies:** Minimal (numpy, pandas, scikit-learn, matplotlib)

## Performance

### Training Time
- Dataset: Iris (150 samples, 4 features)
- 12 models: ~2-3 seconds total
- Frontier extraction: <100ms
- Reasoning + visualization: ~500ms

### Scalability
- **Max recommended dataset size:** 50,000 samples (GridSearchCV limitation)
- **Max features:** 1,000 (objective normalization)
- **Models:** 12 (easily extensible)

## Limitations & Future Work

### Current Limitations
- Latency estimation is heuristic (not actual inference timing)
- Rule-based reasoning (not LLM-powered, designed for easy integration)
- Scikit-learn only (no deep learning)
- Single-machine training only

### Future Enhancements
1. **Real LLM Integration:** Replace rule-based reasoner with Claude API for richer analysis
2. **Deep Learning Support:** Add neural network architectures (PyTorch/TensorFlow)
3. **Distributed Hyperparameter Optimization:** Optuna with parallel backend
4. **Cost-Sensitive Learning:** Incorporate business costs into objectives
5. **Explainability Layer:** SHAP integration for feature importance
6. **Meta-Learning:** Warm-start from similar dataset metadata
7. **Custom Objectives:** User-defined multi-objective functions

## References

### Multi-Objective Optimization
- Pareto optimality and frontier extraction
- Hypervolume as quality metric
- SMAC3 Multi-objective examples

### AutoML
- Architecture search (Neural Architecture Search, DARTS)
- Hyperparameter optimization (GridSearchCV, Optuna)
- Meta-learning (TabPFN, Auto-sklearn)

### Agentic AI
- LLM-guided reasoning for ML decisions
- Dataset characterization and feature engineering
- Interpretable AI for ML practitioners

## License

MIT License — See LICENSE file for details.

## Citation

If you use this system, please cite:

```
@software{pareto_automl_2026,
  title={Multi-Objective Agentic AutoML: Pareto Frontier Explorer},
  author={Pavani, Kaushik},
  year={2026}
}
```

## Contact

For questions or issues, open a GitHub issue or contact the maintainer.
