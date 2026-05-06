"""
H. Feature Engineering Ablation Study Visualization
Show how MAE changes as features are added incrementally
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_ablation_study(
    ablation_results,
    output_dir='./pictures'
):
    """
    Plot ablation study results
    
    Parameters:
    -----------
    ablation_results : dict
        Dictionary of {feature_set_name: mae_value}
        Example: {
            'Baseline (num+cate)': 0.2500,
            '+ Time Features': 0.2450,
            '+ Log Features': 0.2400,
            '+ Per-Year Features': 0.2350,
            '+ Name Freq': 0.2300,
            '+ Box-Cox Target': 0.2250
        }
    output_dir : str, default='./pictures'
        Directory to save output figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare data
    feature_sets = list(ablation_results.keys())
    maes = list(ablation_results.values())
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. Bar plot
    colors = sns.color_palette("husl", len(feature_sets))
    bars = ax1.bar(range(len(feature_sets)), maes, color=colors, 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, mae in zip(bars, maes):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{mae:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add improvement annotations
    for i in range(1, len(maes)):
        improvement = maes[i-1] - maes[i]
        if improvement > 0:
            ax1.annotate(f'-{improvement:.4f}',
                        xy=(i, maes[i]),
                        xytext=(i, maes[i] + (maes[0] - maes[-1]) * 0.05),
                        ha='center', va='bottom',
                        fontsize=9, color='green', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='green', lw=1.5))
    
    ax1.set_xticks(range(len(feature_sets)))
    ax1.set_xticklabels(feature_sets, rotation=45, ha='right', fontsize=10)
    ax1.set_ylabel('Validation MAE', fontsize=12, fontweight='bold')
    ax1.set_title('Ablation Study: MAE vs Feature Sets', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Line plot showing improvement
    ax2.plot(range(len(feature_sets)), maes, marker='o', linewidth=2.5, 
            markersize=10, color='steelblue', alpha=0.8, label='MAE')
    
    # Add improvement annotations
    for i in range(1, len(maes)):
        improvement = maes[i-1] - maes[i]
        if improvement > 0:
            ax2.annotate(f'-{improvement:.4f}',
                        xy=(i, maes[i]),
                        xytext=(i, maes[i] + (maes[0] - maes[-1]) * 0.05),
                        ha='center', va='bottom',
                        fontsize=9, color='green', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='green', lw=1.5))
    
    # Add value labels on points
    for i, mae in enumerate(maes):
        ax2.text(i, mae, f'{mae:.4f}', ha='center', va='bottom',
               fontsize=9, fontweight='bold')
    
    ax2.set_xticks(range(len(feature_sets)))
    ax2.set_xticklabels(feature_sets, rotation=45, ha='right', fontsize=10)
    ax2.set_ylabel('Validation MAE', fontsize=12, fontweight='bold')
    ax2.set_title('Ablation Study: MAE Trend', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Add summary statistics
    total_improvement = maes[0] - maes[-1]
    relative_improvement = (total_improvement / maes[0]) * 100
    
    textstr = f'Total Improvement: {total_improvement:.4f} ({relative_improvement:.2f}%)'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'H_ablation_study.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    # Also save results to CSV
    ablation_df = pd.DataFrame({
        'feature_set': feature_sets,
        'mae': maes,
        'improvement': [0] + [maes[i-1] - maes[i] for i in range(1, len(maes))]
    })
    csv_path = os.path.join(output_dir, 'H_ablation_study.csv')
    ablation_df.to_csv(csv_path, index=False)
    print(f"Saved ablation results to: {csv_path}")
    
    return output_path

