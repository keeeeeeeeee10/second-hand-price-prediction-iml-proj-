"""
D. Model Performance Visualization
Visualize model evaluation results including OOF predictions and residuals
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_model_performance(y_true, y_pred, oof_pred=None, output_dir='./pictures'):
    """
    Plot model performance including OOF predictions and residual analysis
    
    Parameters:
    -----------
    y_true : np.ndarray or pd.Series
        Ground truth values (original space, after inverse Box-Cox)
    y_pred : np.ndarray or pd.Series
        Predicted values (original space, after inverse Box-Cox)
    oof_pred : np.ndarray or pd.Series, optional
        Out-of-fold predictions (if available, will be used for main plot)
    output_dir : str, default='./pictures'
        Directory to save output figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert to numpy arrays
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # Use OOF predictions if available, otherwise use regular predictions
    if oof_pred is not None:
        y_pred_plot = np.array(oof_pred).flatten()
        pred_label = 'OOF Prediction'
    else:
        y_pred_plot = y_pred
        pred_label = 'Prediction'
    
    # Calculate metrics
    mae = mean_absolute_error(y_true, y_pred_plot)
    r2 = r2_score(y_true, y_pred_plot)
    rmse = np.sqrt(np.mean((y_true - y_pred_plot) ** 2))
    
    # Calculate residuals
    residuals = y_true - y_pred_plot
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 12))
    
    # 1. OOF Pred vs GT scatter plot with y=x line
    ax1 = plt.subplot(2, 3, 1)
    
    # Use hexbin for dense data, scatter for sparse
    if len(y_true) > 10000:
        hb = ax1.hexbin(y_true, y_pred_plot, gridsize=50, cmap='YlOrRd', mincnt=1)
        plt.colorbar(hb, ax=ax1, label='Count')
    else:
        ax1.scatter(y_true, y_pred_plot, alpha=0.5, s=20, edgecolors='none', c='steelblue')
    
    # Add y=x reference line
    min_val = min(y_true.min(), y_pred_plot.min())
    max_val = max(y_true.max(), y_pred_plot.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 
            'r--', linewidth=2.5, label='y=x (Perfect Prediction)', alpha=0.8)
    
    # Add metrics text
    textstr = f'MAE: {mae:.2f}\nR²: {r2:.4f}\nRMSE: {rmse:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, fontweight='bold')
    
    ax1.set_xlabel('Ground Truth (Price)', fontsize=12)
    ax1.set_ylabel(f'{pred_label} (Price)', fontsize=12)
    ax1.set_title(f'{pred_label} vs Ground Truth', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Residual vs Predicted value
    ax2 = plt.subplot(2, 3, 2)
    
    if len(y_pred_plot) > 10000:
        hb2 = ax2.hexbin(y_pred_plot, residuals, gridsize=50, cmap='YlGnBu', mincnt=1)
        plt.colorbar(hb2, ax=ax2, label='Count')
    else:
        ax2.scatter(y_pred_plot, residuals, alpha=0.5, s=20, edgecolors='none', c='coral')
    
    # Add zero reference line
    ax2.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.8, label='Zero Residual')
    
    # Add LOWESS trend line for residual pattern
    if len(y_pred_plot) > 100:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sorted_idx = np.argsort(y_pred_plot)
        sorted_pred = y_pred_plot[sorted_idx]
        sorted_res = residuals[sorted_idx]
        lowess_result = lowess(sorted_res, sorted_pred, frac=0.3, it=3)
        ax2.plot(lowess_result[:, 0], lowess_result[:, 1], 
               'b-', linewidth=2.5, label='LOWESS Trend', alpha=0.8)
    
    ax2.set_xlabel('Predicted Value', fontsize=12)
    ax2.set_ylabel('Residual (GT - Pred)', fontsize=12)
    ax2.set_title('Residual vs Predicted Value', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Residual distribution histogram
    ax3 = plt.subplot(2, 3, 3)
    
    ax3.hist(residuals, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')
    
    # Add normal distribution overlay for comparison
    from scipy import stats
    mu, sigma = residuals.mean(), residuals.std()
    x_norm = np.linspace(residuals.min(), residuals.max(), 100)
    y_norm = stats.norm.pdf(x_norm, mu, sigma)
    ax3.plot(x_norm, y_norm, 'r-', linewidth=2, label=f'Normal(μ={mu:.2f}, σ={sigma:.2f})', alpha=0.8)
    
    # Add statistics
    textstr = f'Mean: {mu:.2f}\nStd: {sigma:.2f}\nSkew: {stats.skew(residuals):.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax3.text(0.05, 0.95, textstr, transform=ax3.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, fontweight='bold')
    
    ax3.set_xlabel('Residual', fontsize=12)
    ax3.set_ylabel('Density', fontsize=12)
    ax3.set_title('Residual Distribution', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Q-Q plot of residuals
    ax4 = plt.subplot(2, 3, 4)
    
    from scipy.stats import probplot
    probplot(residuals, dist="norm", plot=ax4)
    ax4.set_title('Q-Q Plot: Residuals', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Error distribution by prediction range
    ax5 = plt.subplot(2, 3, 5)
    
    # Divide predictions into bins
    n_bins = 10
    bin_edges = np.linspace(y_pred_plot.min(), y_pred_plot.max(), n_bins + 1)
    bin_indices = np.digitize(y_pred_plot, bin_edges)
    
    bin_maes = []
    bin_centers = []
    for i in range(1, n_bins + 1):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_maes.append(mean_absolute_error(y_true[mask], y_pred_plot[mask]))
            bin_centers.append((bin_edges[i-1] + bin_edges[i]) / 2)
    
    ax5.bar(bin_centers, bin_maes, width=(bin_edges[1] - bin_edges[0]) * 0.8,
           color='steelblue', alpha=0.7, edgecolor='black', linewidth=1)
    ax5.set_xlabel('Predicted Value (Bin Center)', fontsize=12)
    ax5.set_ylabel('MAE', fontsize=12)
    ax5.set_title('MAE by Prediction Range', fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Performance metrics summary
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    # Create metrics table
    metrics_data = [
        ['Metric', 'Value'],
        ['MAE', f'{mae:.2f}'],
        ['RMSE', f'{rmse:.2f}'],
        ['R² Score', f'{r2:.4f}'],
        ['Mean Residual', f'{residuals.mean():.2f}'],
        ['Std Residual', f'{residuals.std():.2f}'],
        ['Residual Skewness', f'{stats.skew(residuals):.3f}'],
    ]
    
    table = ax6.table(cellText=metrics_data[1:], colLabels=metrics_data[0],
                     cellLoc='center', loc='center',
                     colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    
    # Style the header
    for i in range(2):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style the data cells
    for i in range(1, len(metrics_data)):
        for j in range(2):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    ax6.set_title('Model Performance Metrics', fontsize=13, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'D_model_performance.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    return output_path

