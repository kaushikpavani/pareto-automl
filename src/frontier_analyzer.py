"""
Frontier analysis and visualization.

This module provides:
1. Pareto frontier visualization (3D scatter, 2D projections)
2. Trade-off curve analysis
3. Performance comparison tables
4. Deployment guidance
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from .pareto_checker import ParetoSolution


class FrontierAnalyzer:
    """
    Analyze and visualize Pareto frontier.
    """

    @staticmethod
    def visualize_frontier(
        pareto_solutions: List[ParetoSolution],
        output_path: str = 'pareto_frontier.png'
    ) -> None:
        """
        Create comprehensive frontier visualization.
        
        Generates:
        1. 3D scatter: Accuracy vs Latency vs Complexity (size=hypervolume)
        2. 2D projection 1: Accuracy vs Latency
        3. 2D projection 2: Accuracy vs Complexity
        4. 2D projection 3: Latency vs Complexity
        5. Trade-off curve (sorted by accuracy)
        6. Hypervolume ranking
        
        Args:
            pareto_solutions: List of ParetoSolution
            output_path: Where to save the figure
        """
        if not pareto_solutions:
            print("No solutions to visualize")
            return
        
        # Extract data
        accuracies = [sol.metrics.accuracy for sol in pareto_solutions]
        latencies = [sol.metrics.latency for sol in pareto_solutions]
        complexities = [sol.metrics.complexity for sol in pareto_solutions]
        hypervolumes = [sol.hypervolume for sol in pareto_solutions]
        names = [sol.name for sol in pareto_solutions]
        
        # Normalize hypervolumes for visualization
        min_hv = min(hypervolumes) if hypervolumes else 1
        max_hv = max(hypervolumes) if hypervolumes else 1
        if max_hv > min_hv:
            normalized_hv = [(hv - min_hv) / (max_hv - min_hv) * 300 + 50 for hv in hypervolumes]
        else:
            normalized_hv = [100] * len(hypervolumes)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 10))
        
        # Color map for models
        colors = plt.cm.tab20(np.linspace(0, 1, len(pareto_solutions)))
        
        # 1. 3D Scatter (Accuracy vs Latency vs Complexity, size=hypervolume)
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        scatter = ax1.scatter(
            accuracies, latencies, complexities,
            s=normalized_hv, c=range(len(pareto_solutions)),
            cmap='viridis', alpha=0.6, edgecolors='black', linewidth=1.5
        )
        ax1.set_xlabel('Accuracy', fontsize=10, fontweight='bold')
        ax1.set_ylabel('Latency (normalized)', fontsize=10, fontweight='bold')
        ax1.set_zlabel('Complexity (normalized)', fontsize=10, fontweight='bold')
        ax1.set_title('3D Frontier\n(bubble size = hypervolume)', fontsize=11, fontweight='bold')
        
        # Add labels to points
        for i, name in enumerate(names):
            short_name = name.split('(')[0].strip()[:15]
            ax1.text(accuracies[i], latencies[i], complexities[i], short_name, fontsize=7)
        
        # 2. Accuracy vs Latency (2D projection)
        ax2 = fig.add_subplot(2, 3, 2)
        for i, (acc, lat, name) in enumerate(zip(accuracies, latencies, names)):
            short_name = name.split('(')[0].strip()[:12]
            ax2.scatter(acc, lat, s=normalized_hv[i], alpha=0.6, edgecolors='black', linewidth=1)
            ax2.annotate(short_name, (acc, lat), fontsize=7, ha='right')
        
        # Draw Pareto frontier line (convex hull approximation)
        sorted_indices = sorted(range(len(accuracies)), key=lambda i: accuracies[i])
        sorted_acc = [accuracies[i] for i in sorted_indices]
        sorted_lat = [latencies[i] for i in sorted_indices]
        ax2.plot(sorted_acc, sorted_lat, 'k--', alpha=0.3, label='Frontier envelope')
        
        ax2.set_xlabel('Accuracy', fontsize=10, fontweight='bold')
        ax2.set_ylabel('Latency (normalized)', fontsize=10, fontweight='bold')
        ax2.set_title('Trade-off: Accuracy vs Latency', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # 3. Accuracy vs Complexity (2D projection)
        ax3 = fig.add_subplot(2, 3, 3)
        for i, (acc, comp, name) in enumerate(zip(accuracies, complexities, names)):
            short_name = name.split('(')[0].strip()[:12]
            ax3.scatter(acc, comp, s=normalized_hv[i], alpha=0.6, edgecolors='black', linewidth=1)
            ax3.annotate(short_name, (acc, comp), fontsize=7, ha='right')
        
        ax3.set_xlabel('Accuracy', fontsize=10, fontweight='bold')
        ax3.set_ylabel('Complexity (normalized)', fontsize=10, fontweight='bold')
        ax3.set_title('Trade-off: Accuracy vs Complexity', fontsize=11, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. Latency vs Complexity (2D projection)
        ax4 = fig.add_subplot(2, 3, 4)
        for i, (lat, comp, name) in enumerate(zip(latencies, complexities, names)):
            short_name = name.split('(')[0].strip()[:12]
            ax4.scatter(lat, comp, s=normalized_hv[i], alpha=0.6, edgecolors='black', linewidth=1)
            ax4.annotate(short_name, (lat, comp), fontsize=7, ha='right')
        
        ax4.set_xlabel('Latency (normalized)', fontsize=10, fontweight='bold')
        ax4.set_ylabel('Complexity (normalized)', fontsize=10, fontweight='bold')
        ax4.set_title('Trade-off: Latency vs Complexity', fontsize=11, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 5. Model Ranking by Hypervolume
        ax5 = fig.add_subplot(2, 3, 5)
        ranked_indices = sorted(range(len(hypervolumes)), key=lambda i: hypervolumes[i], reverse=True)
        ranked_names = [names[i].split('(')[0].strip() for i in ranked_indices]
        ranked_hv = [hypervolumes[i] for i in ranked_indices]
        
        bars = ax5.barh(range(len(ranked_names)), ranked_hv, color=colors[ranked_indices])
        ax5.set_yticks(range(len(ranked_names)))
        ax5.set_yticklabels(ranked_names, fontsize=8)
        ax5.set_xlabel('Hypervolume Contribution', fontsize=10, fontweight='bold')
        ax5.set_title('Models by Hypervolume (Quality)', fontsize=11, fontweight='bold')
        ax5.invert_yaxis()
        
        # Add values on bars
        for i, (bar, hv) in enumerate(zip(bars, ranked_hv)):
            ax5.text(hv, i, f' {hv:.4f}', va='center', fontsize=7)
        
        # 6. Metrics Comparison Table (top models)
        ax6 = fig.add_subplot(2, 3, 6)
        ax6.axis('tight')
        ax6.axis('off')
        
        # Create table data (top 5 models)
        table_data = []
        table_data.append(['Rank', 'Model', 'Acc', 'Lat', 'Cmp', 'Time'])
        
        for i, sol in enumerate(pareto_solutions[:5]):
            short_name = sol.name.split('(')[0].strip()[:10]
            table_data.append([
                str(sol.rank),
                short_name,
                f"{sol.metrics.accuracy:.2f}",
                f"{sol.metrics.latency:.2f}",
                f"{sol.metrics.complexity:.2f}",
                f"{sol.metrics.training_time:.2f}"
            ])
        
        table = ax6.table(
            cellText=table_data,
            cellLoc='center',
            loc='center',
            colWidths=[0.08, 0.35, 0.1, 0.1, 0.1, 0.1]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.8)
        
        # Style header
        for i in range(6):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Alternate row colors
        for i in range(1, len(table_data)):
            for j in range(6):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
                else:
                    table[(i, j)].set_facecolor('#ffffff')
        
        ax6.set_title('Top Models Performance', fontsize=11, fontweight='bold', pad=20)
        
        plt.suptitle(
            'Multi-Objective Pareto AutoML Frontier Analysis',
            fontsize=14, fontweight='bold', y=0.98
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✓ Visualization saved to {output_path}")
        plt.close()

    @staticmethod
    def create_comparison_table(
        pareto_solutions: List[ParetoSolution],
        output_path: str = 'frontier_comparison.csv'
    ) -> str:
        """
        Create detailed comparison table of all frontier models.
        
        Args:
            pareto_solutions: List of ParetoSolution
            output_path: Where to save CSV
            
        Returns:
            CSV content as string
        """
        lines = [
            "Rank,Model,Accuracy,Latency,Complexity,Training_Time,Hypervolume,Domination_Count"
        ]
        
        for sol in pareto_solutions:
            line = (
                f"{sol.rank},"
                f'"{sol.name}",'
                f"{sol.metrics.accuracy:.4f},"
                f"{sol.metrics.latency:.4f},"
                f"{sol.metrics.complexity:.4f},"
                f"{sol.metrics.training_time:.4f},"
                f"{sol.hypervolume:.6f},"
                f"{sol.domination_count}"
            )
            lines.append(line)
        
        csv_content = "\n".join(lines)
        
        with open(output_path, 'w') as f:
            f.write(csv_content)
        
        print(f"✓ Comparison table saved to {output_path}")
        return csv_content

    @staticmethod
    def get_deployment_guide(
        pareto_solutions: List[ParetoSolution],
        reasoning_output: Dict
    ) -> str:
        """
        Generate deployment guide based on frontier and reasoning.
        
        Args:
            pareto_solutions: Pareto frontier
            reasoning_output: Agentic reasoning output
            
        Returns:
            Formatted deployment guide
        """
        lines = [
            "\n" + "="*80,
            "DEPLOYMENT GUIDE: WHICH MODEL FOR WHICH SCENARIO?",
            "="*80 + "\n"
        ]
        
        scenarios = reasoning_output.get('deployment_scenarios', {})
        
        for scenario, model_name in scenarios.items():
            # Find the model in frontier
            model = next((sol for sol in pareto_solutions if sol.name == model_name), None)
            if model:
                lines.append(f"📌 SCENARIO: {scenario.upper().replace('_', ' ')}")
                lines.append(f"   Model: {model.name}")
                lines.append(f"   Accuracy:  {model.metrics.accuracy:.3f}")
                lines.append(f"   Latency:   {model.metrics.latency:.3f}")
                lines.append(f"   Complexity: {model.metrics.complexity:.3f}")
                lines.append("")
        
        return "\n".join(lines)
