"""
E. Cross-Validation Stability Visualization
Visualize KFold MAE distribution and multi-seed ensemble stability
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_cv_stability(
    fold_residuals=None, 
    fold_oof_maes=None,
    seed_oof_maes=None, 
    output_dir='./pictures'
):
    """
    Plot cross-validation stability visualizations
    
    Parameters:
    -----------
    fold_residuals : dict, optional
        OOF residuals for each fold. Format: {fold_idx: residuals_array}
        residuals = oof_pred - y_true (in original space)
    fold_oof_maes : dict, optional
        OOF MAE for each fold. Format: {fold_idx: mae_value}
    seed_oof_maes : dict, optional
        OOF MAE for different seeds. Format: {seed: oof_mae_value}
        This is the OOF MAE for each seed, not ensemble MAE
    output_dir : str, default='./pictures'
        Directory to save output figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    
    # 1. KFold OOF Residuals Distribution (boxplot by fold)
    ax1 = plt.subplot(2, 2, 1)
    
    if fold_residuals is not None and len(fold_residuals) > 0:
        # Prepare data for boxplot
        data_to_plot = []
        labels = []
        fold_indices = sorted(fold_residuals.keys())
        
        for fold_idx in fold_indices:
            residuals = fold_residuals[fold_idx]
            data_to_plot.append(residuals)
            labels.append(f'Fold {fold_idx + 1}')
        
        # Boxplot
        bp = ax1.boxplot(data_to_plot, labels=labels, patch_artist=True, widths=0.6)
        colors = sns.color_palette("husl", len(data_to_plot))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Add zero reference line
        ax1.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.8, label='Zero Residual')
        
        ax1.set_ylabel('Residual (OOF Pred - True)', fontsize=12)
        ax1.set_xlabel('Fold', fontsize=12)
        ax1.set_title('OOF Residuals Distribution by Fold', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add statistics text
        stats_text = []
        for fold_idx in fold_indices:
            residuals = fold_residuals[fold_idx]
            mean_res = np.mean(residuals)
            std_res = np.std(residuals)
            stats_text.append(f'Fold {fold_idx + 1}: {mean_res:.2f} ± {std_res:.2f}')
        
        textstr = '\n'.join(stats_text[:5])  # Show first 5 folds
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)
    else:
        ax1.text(0.5, 0.5, 'No OOF residuals data available', 
                ha='center', va='center', transform=ax1.transAxes, fontsize=12)
        ax1.set_title('OOF Residuals Distribution by Fold', fontsize=13, fontweight='bold')
    
    # 2. Multi-Seed OOF MAE Comparison
    ax2 = plt.subplot(2, 2, 2)
    
    if seed_oof_maes is not None:
        if isinstance(seed_oof_maes, dict):
            seeds = list(seed_oof_maes.keys())
            oof_maes = list(seed_oof_maes.values())
        else:
            # Assume seed_list is provided or use default
            seeds = [f'Seed {i+1}' for i in range(len(seed_oof_maes))]
            oof_maes = seed_oof_maes
        
        bars = ax2.bar(seeds, oof_maes, color=sns.color_palette("husl", len(oof_maes)), 
                      alpha=0.7, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, val in zip(bars, oof_maes):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.4f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Add mean line
        mean_mae = np.mean(oof_maes)
        ax2.axhline(y=mean_mae, color='r', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_mae:.4f}', alpha=0.8)
        ax2.legend()
        
        ax2.set_ylabel('OOF MAE', fontsize=12)
        ax2.set_xlabel('Seed', fontsize=12)
        ax2.set_title('Multi-Seed OOF MAE Comparison', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
    else:
        ax2.text(0.5, 0.5, 'No seed OOF MAE data available', 
                ha='center', va='center', transform=ax2.transAxes, fontsize=12)
        ax2.set_title('Multi-Seed OOF MAE Comparison', fontsize=13, fontweight='bold')
    
    # 3. OOF Residuals Distribution (all folds combined)
    ax3 = plt.subplot(2, 2, 3)
    
    if fold_residuals is not None and len(fold_residuals) > 0:
        # Combine all residuals
        all_residuals = []
        for residuals in fold_residuals.values():
            all_residuals.extend(residuals)
        all_residuals = np.array(all_residuals)
        
        # Histogram
        ax3.hist(all_residuals, bins=50, density=True, alpha=0.7, 
                color='steelblue', edgecolor='black')
        
        # Add normal distribution overlay
        from scipy import stats
        mu, sigma = all_residuals.mean(), all_residuals.std()
        x_norm = np.linspace(all_residuals.min(), all_residuals.max(), 100)
        y_norm = stats.norm.pdf(x_norm, mu, sigma)
        ax3.plot(x_norm, y_norm, 'r-', linewidth=2, 
                label=f'Normal(μ={mu:.2f}, σ={sigma:.2f})', alpha=0.8)
        
        # Add zero reference line
        ax3.axvline(x=0, color='green', linestyle='--', linewidth=2, 
                   label='Zero Residual', alpha=0.8)
        
        # Add statistics
        textstr = f'Mean: {mu:.2f}\nStd: {sigma:.2f}\nSkew: {stats.skew(all_residuals):.3f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax3.text(0.05, 0.95, textstr, transform=ax3.transAxes, fontsize=10,
                verticalalignment='top', bbox=props, fontweight='bold')
        
        ax3.set_xlabel('Residual (OOF Pred - True)', fontsize=12)
        ax3.set_ylabel('Density', fontsize=12)
        ax3.set_title('OOF Residuals Distribution (All Folds)', fontsize=13, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No OOF residuals data available', 
                ha='center', va='center', transform=ax3.transAxes, fontsize=12)
        ax3.set_title('OOF Residuals Distribution (All Folds)', fontsize=13, fontweight='bold')
    
    # 4. Stability metrics summary
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    
    metrics_data = []
    
    if fold_oof_maes is not None and len(fold_oof_maes) > 0:
        maes = list(fold_oof_maes.values())
        mean_mae = np.mean(maes)
        std_mae = np.std(maes)
        cv = std_mae / mean_mae if mean_mae > 0 else 0
        metrics_data.append(['KFold OOF', 'All Folds', f'{mean_mae:.4f}', f'{std_mae:.4f}', f'{cv:.4f}'])
        
        # Add individual fold MAEs
        for fold_idx, mae in sorted(fold_oof_maes.items()):
            metrics_data.append(['KFold OOF', f'Fold {fold_idx + 1}', f'{mae:.4f}', 'N/A', 'N/A'])
    
    if seed_oof_maes is not None:
        if isinstance(seed_oof_maes, dict):
            maes = list(seed_oof_maes.values())
            seeds = list(seed_oof_maes.keys())
        else:
            maes = seed_oof_maes
            seeds = [f'Seed {i+1}' for i in range(len(seed_oof_maes))]
        
        mean_mae = np.mean(maes)
        std_mae = np.std(maes)
        cv = std_mae / mean_mae if mean_mae > 0 else 0
        metrics_data.append(['Multi-Seed OOF', 'All Seeds', f'{mean_mae:.4f}', f'{std_mae:.4f}', f'{cv:.4f}'])
        
        # Add individual seed OOF MAEs
        for seed, mae in zip(seeds, maes):
            metrics_data.append(['Multi-Seed OOF', f'{seed}', f'{mae:.4f}', 'N/A', 'N/A'])
    
    if metrics_data:
        table_data = [['Type', 'Group', 'Mean MAE', 'Std MAE', 'CV']] + metrics_data
        table = ax4.table(cellText=table_data[1:], colLabels=table_data[0],
                         cellLoc='center', loc='center',
                         colWidths=[0.2, 0.2, 0.2, 0.2, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style the header
        for i in range(5):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Style the data cells
        for i in range(1, len(table_data)):
            for j in range(5):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
    
    ax4.set_title('Stability Metrics Summary', fontsize=13, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'E_cv_stability.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    return output_path

