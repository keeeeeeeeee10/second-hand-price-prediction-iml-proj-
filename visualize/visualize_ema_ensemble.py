"""
F. EMA and Multi-Seed Ensemble Contribution Visualization
Visualize the contribution of EMA and multi-seed ensemble
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_ema_ensemble_contribution(
    single_model_mae=None,
    ema_model_mae=None,
    multi_seed_ensemble_mae=None,
    fold_ema_comparison=None,
    output_dir='./pictures'
):
    """
    Plot EMA and multi-seed ensemble contribution visualizations
    
    Parameters:
    -----------
    single_model_mae : float or dict, optional
        Single model MAE. Can be:
        - float: single MAE value
        - dict: {fold: mae} for fold-wise comparison
    ema_model_mae : float or dict, optional
        EMA model MAE. Can be:
        - float: single MAE value
        - dict: {fold: mae} for fold-wise comparison
    multi_seed_ensemble_mae : float, optional
        Multi-seed ensemble MAE value
    fold_ema_comparison : dict, optional
        Comparison of EMA on/off for each fold. Format:
        {fold_idx: {'no_ema': mae, 'with_ema': mae}}
    output_dir : str, default='./pictures'
        Directory to save output figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 10))
    
    # 1. Single model vs EMA vs Multi-seed ensemble comparison
    ax1 = plt.subplot(2, 3, 1)
    
    if single_model_mae is not None or ema_model_mae is not None or multi_seed_ensemble_mae is not None:
        methods = []
        maes = []
        colors_list = []
        
        if single_model_mae is not None:
            if isinstance(single_model_mae, dict):
                mae_val = np.mean(list(single_model_mae.values()))
            else:
                mae_val = single_model_mae
            methods.append('Single Model')
            maes.append(mae_val)
            colors_list.append('steelblue')
        
        if ema_model_mae is not None:
            if isinstance(ema_model_mae, dict):
                mae_val = np.mean(list(ema_model_mae.values()))
            else:
                mae_val = ema_model_mae
            methods.append('EMA Model')
            maes.append(mae_val)
            colors_list.append('coral')
        
        if multi_seed_ensemble_mae is not None:
            methods.append('Multi-Seed\nEnsemble')
            maes.append(multi_seed_ensemble_mae)
            colors_list.append('green')
        
        bars = ax1.bar(methods, maes, color=colors_list, alpha=0.7, 
                      edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, val in zip(bars, maes):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Calculate improvement percentages
        if len(maes) > 1:
            baseline = maes[0]
            improvements = []
            for mae in maes[1:]:
                improvement = (baseline - mae) / baseline * 100
                improvements.append(improvement)
            
            # Add improvement annotations
            for i, (bar, imp) in enumerate(zip(bars[1:], improvements), 1):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + max(maes) * 0.02,
                        f'↓{imp:.2f}%',
                        ha='center', va='bottom', fontsize=10, color='green', fontweight='bold')
        
        ax1.set_ylabel('Validation MAE', fontsize=12)
        ax1.set_title('Model Comparison: Single vs EMA vs Ensemble', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
    else:
        ax1.text(0.5, 0.5, 'No comparison data available', 
                ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        ax1.set_title('Model Comparison', fontsize=13, fontweight='bold')
    
    # 2. Fold-wise EMA comparison (if available)
    ax2 = plt.subplot(2, 3, 2)
    
    if fold_ema_comparison is not None:
        folds = sorted(fold_ema_comparison.keys())
        no_ema_maes = [fold_ema_comparison[f]['no_ema'] for f in folds]
        with_ema_maes = [fold_ema_comparison[f]['with_ema'] for f in folds]
        
        x = np.arange(len(folds))
        width = 0.35
        
        bars1 = ax2.bar(x - width/2, no_ema_maes, width, label='No EMA', 
                       color='steelblue', alpha=0.7, edgecolor='black')
        bars2 = ax2.bar(x + width/2, with_ema_maes, width, label='With EMA', 
                       color='coral', alpha=0.7, edgecolor='black')
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax2.set_xlabel('Fold Index', fontsize=12)
        ax2.set_ylabel('MAE', fontsize=12)
        ax2.set_title('EMA Effect: Fold-wise Comparison', fontsize=13, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([f'Fold {f}' for f in folds])
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Calculate average improvement
        avg_improvement = np.mean([(no_ema - with_ema) / no_ema * 100 
                                  for no_ema, with_ema in zip(no_ema_maes, with_ema_maes)])
        textstr = f'Avg Improvement: {avg_improvement:.2f}%'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes, fontsize=10,
                verticalalignment='top', bbox=props, fontweight='bold')
    else:
        ax2.text(0.5, 0.5, 'No fold-wise EMA comparison data', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('EMA Effect: Fold-wise Comparison', fontsize=13, fontweight='bold')
    
    # 3. Improvement breakdown
    ax3 = plt.subplot(2, 3, 3)
    
    if single_model_mae is not None and ema_model_mae is not None and multi_seed_ensemble_mae is not None:
        if isinstance(single_model_mae, dict):
            single_mae = np.mean(list(single_model_mae.values()))
        else:
            single_mae = single_model_mae
        
        if isinstance(ema_model_mae, dict):
            ema_mae = np.mean(list(ema_model_mae.values()))
        else:
            ema_mae = ema_model_mae
        
        ema_improvement = (single_mae - ema_mae) / single_mae * 100
        ensemble_improvement = (single_mae - multi_seed_ensemble_mae) / single_mae * 100
        total_improvement = ensemble_improvement
        
        improvements = {
            'EMA Contribution': ema_improvement,
            'Multi-Seed Contribution': ensemble_improvement - ema_improvement,
            'Total Improvement': total_improvement
        }
        
        categories = list(improvements.keys())
        values = list(improvements.values())
        colors_bar = ['coral', 'green', 'darkgreen']
        
        bars = ax3.barh(categories, values, color=colors_bar, alpha=0.7, 
                        edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for bar, val in zip(bars, values):
            width = bar.get_width()
            ax3.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{val:.2f}%',
                    ha='left' if width > 0 else 'right', va='center', 
                    fontsize=11, fontweight='bold')
        
        ax3.set_xlabel('Improvement (%)', fontsize=12)
        ax3.set_title('Contribution Breakdown', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='x')
    else:
        ax3.text(0.5, 0.5, 'No improvement data available', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('Contribution Breakdown', fontsize=13, fontweight='bold')
    
    # 4. Method comparison (detailed)
    ax4 = plt.subplot(2, 3, 4)
    
    if single_model_mae is not None or ema_model_mae is not None or multi_seed_ensemble_mae is not None:
        methods_detailed = []
        maes_detailed = []
        
        if single_model_mae is not None:
            if isinstance(single_model_mae, dict):
                methods_detailed.extend([f'Single (Fold {f})' for f in single_model_mae.keys()])
                maes_detailed.extend(single_model_mae.values())
            else:
                methods_detailed.append('Single Model')
                maes_detailed.append(single_model_mae)
        
        if ema_model_mae is not None:
            if isinstance(ema_model_mae, dict):
                methods_detailed.extend([f'EMA (Fold {f})' for f in ema_model_mae.keys()])
                maes_detailed.extend(ema_model_mae.values())
            else:
                methods_detailed.append('EMA Model')
                maes_detailed.append(ema_model_mae)
        
        if multi_seed_ensemble_mae is not None:
            methods_detailed.append('Multi-Seed Ensemble')
            maes_detailed.append(multi_seed_ensemble_mae)
        
        # Create grouped comparison
        y_pos = np.arange(len(methods_detailed))
        colors_detailed = []
        for method in methods_detailed:
            if 'Single' in method:
                colors_detailed.append('steelblue')
            elif 'EMA' in method:
                colors_detailed.append('coral')
            else:
                colors_detailed.append('green')
        
        bars = ax4.barh(y_pos, maes_detailed, color=colors_detailed, alpha=0.7, 
                       edgecolor='black', linewidth=1)
        
        # Add value labels
        for bar, val in zip(bars, maes_detailed):
            width = bar.get_width()
            ax4.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{val:.4f}',
                    ha='left', va='center', fontsize=9, fontweight='bold')
        
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(methods_detailed, fontsize=9)
        ax4.set_xlabel('MAE', fontsize=12)
        ax4.set_title('Detailed Method Comparison', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='x')
    else:
        ax4.text(0.5, 0.5, 'No detailed comparison data', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Detailed Method Comparison', fontsize=13, fontweight='bold')
    
    # 5. Summary statistics table
    ax5 = plt.subplot(2, 3, 5)
    ax5.axis('off')
    
    summary_data = []
    if single_model_mae is not None:
        if isinstance(single_model_mae, dict):
            single_val = np.mean(list(single_model_mae.values()))
            single_std = np.std(list(single_model_mae.values()))
        else:
            single_val = single_model_mae
            single_std = 0
        summary_data.append(['Single Model', f'{single_val:.4f}', f'{single_std:.4f}'])
    
    if ema_model_mae is not None:
        if isinstance(ema_model_mae, dict):
            ema_val = np.mean(list(ema_model_mae.values()))
            ema_std = np.std(list(ema_model_mae.values()))
        else:
            ema_val = ema_model_mae
            ema_std = 0
        summary_data.append(['EMA Model', f'{ema_val:.4f}', f'{ema_std:.4f}'])
    
    if multi_seed_ensemble_mae is not None:
        summary_data.append(['Multi-Seed Ensemble', f'{multi_seed_ensemble_mae:.4f}', 'N/A'])
    
    if summary_data:
        table_data = [['Method', 'Mean MAE', 'Std MAE']] + summary_data
        table = ax5.table(cellText=table_data[1:], colLabels=table_data[0],
                         cellLoc='center', loc='center',
                         colWidths=[0.4, 0.3, 0.3])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        
        # Style the header
        for i in range(3):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Style the data cells
        for i in range(1, len(table_data)):
            for j in range(3):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
    
    ax5.set_title('Summary Statistics', fontsize=13, fontweight='bold', pad=20)
    
    # 6. Improvement visualization
    ax6 = plt.subplot(2, 3, 6)
    
    if single_model_mae is not None and (ema_model_mae is not None or multi_seed_ensemble_mae is not None):
        if isinstance(single_model_mae, dict):
            baseline = np.mean(list(single_model_mae.values()))
        else:
            baseline = single_model_mae
        
        improvements = []
        labels = []
        
        if ema_model_mae is not None:
            if isinstance(ema_model_mae, dict):
                ema_val = np.mean(list(ema_model_mae.values()))
            else:
                ema_val = ema_model_mae
            improvements.append((baseline - ema_val) / baseline * 100)
            labels.append('EMA')
        
        if multi_seed_ensemble_mae is not None:
            improvements.append((baseline - multi_seed_ensemble_mae) / baseline * 100)
            labels.append('Multi-Seed\nEnsemble')
        
        colors_imp = ['coral', 'green'][:len(improvements)]
        bars = ax6.bar(labels, improvements, color=colors_imp, alpha=0.7, 
                      edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for bar, val in zip(bars, improvements):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}%',
                    ha='center', va='bottom' if val > 0 else 'top', 
                    fontsize=11, fontweight='bold')
        
        ax6.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax6.set_ylabel('Improvement (%)', fontsize=12)
        ax6.set_title('Improvement Over Single Model', fontsize=13, fontweight='bold')
        ax6.grid(True, alpha=0.3, axis='y')
    else:
        ax6.text(0.5, 0.5, 'No improvement data available', 
                ha='center', va='center', transform=ax6.transAxes, fontsize=12)
        ax6.set_title('Improvement Over Single Model', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'F_ema_ensemble_contribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    return output_path

