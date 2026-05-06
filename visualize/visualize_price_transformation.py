"""
A. Price Transformation Visualization
Visualize price distribution before and after Box-Cox transformation
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as scipy_stats
from scipy.special import inv_boxcox
from scipy.stats import probplot

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_price_transformation(train_df, boxcox_lambda, boxcox_shift=1, output_dir='./pictures', price_is_transformed=False):
    """
    Plot price distribution before and after Box-Cox transformation
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        Training dataframe with 'price' column
    boxcox_lambda : float
        Box-Cox transformation lambda parameter
    boxcox_shift : float, default=1
        Shift value used in Box-Cox transformation
    output_dir : str, default='./pictures'
        Directory to save output figures
    price_is_transformed : bool, default=False
        If True, assumes 'price' column is already Box-Cox transformed
        If False, assumes 'price' column is original and will apply transformation
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if price_is_transformed:
        # Price is already transformed, need to inverse transform to get original
        price_boxcox = train_df['price'].copy().values
        price_series = price_boxcox
        # Inverse Box-Cox transformation
        price_original = inv_boxcox(price_boxcox, boxcox_lambda) - boxcox_shift
    else:
        # Extract original price and apply Box-Cox transformation
        price_original = train_df['price'].copy().values
        price_series = price_original + boxcox_shift
        price_boxcox = scipy_stats.boxcox(price_series, lmbda=boxcox_lambda)
    
    # Calculate skewness
    skew_original = scipy_stats.skew(price_original)
    skew_boxcox = scipy_stats.skew(price_boxcox)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Original price distribution (histogram + KDE)
    ax1 = plt.subplot(2, 3, 1)
    ax1.hist(price_original, bins=50, density=True, alpha=0.7, color='steelblue', label='Histogram')
    # Use scipy.stats.gaussian_kde for KDE plot
    from scipy.stats import gaussian_kde
    kde_original = gaussian_kde(price_original)
    x_original = np.linspace(price_original.min(), price_original.max(), 200)
    ax1.plot(x_original, kde_original(x_original), color='darkblue', linewidth=2, label='KDE')
    ax1.set_xlabel('Price (Original)', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title(f'Original Price Distribution\n(Skewness: {skew_original:.3f})', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Box-Cox transformed price distribution (histogram + KDE)
    ax2 = plt.subplot(2, 3, 2)
    ax2.hist(price_boxcox, bins=50, density=True, alpha=0.7, color='coral', label='Histogram')
    # Use scipy.stats.gaussian_kde for KDE plot
    kde_boxcox = gaussian_kde(price_boxcox)
    x_boxcox = np.linspace(price_boxcox.min(), price_boxcox.max(), 200)
    ax2.plot(x_boxcox, kde_boxcox(x_boxcox), color='darkred', linewidth=2, label='KDE')
    ax2.set_xlabel('Price (Box-Cox Transformed)', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title(f'Box-Cox Transformed Price Distribution\n(Skewness: {skew_boxcox:.3f}, λ={boxcox_lambda:.4f})', 
                  fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Side-by-side comparison
    ax3 = plt.subplot(2, 3, 3)
    ax3.hist(price_original, bins=50, density=True, alpha=0.6, color='steelblue', label='Original')
    ax3.hist(price_boxcox, bins=50, density=True, alpha=0.6, color='coral', label='Box-Cox')
    ax3.set_xlabel('Price', fontsize=12)
    ax3.set_ylabel('Density', fontsize=12)
    ax3.set_title('Distribution Comparison', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. QQ-plot for original price
    ax4 = plt.subplot(2, 3, 4)
    probplot(price_original, dist="norm", plot=ax4)
    ax4.set_title(f'Q-Q Plot: Original Price\n(Skewness: {skew_original:.3f})', 
                  fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. QQ-plot for Box-Cox transformed price
    ax5 = plt.subplot(2, 3, 5)
    probplot(price_boxcox, dist="norm", plot=ax5)
    ax5.set_title(f'Q-Q Plot: Box-Cox Transformed\n(Skewness: {skew_boxcox:.3f})', 
                  fontsize=13, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 6. Skewness comparison bar chart
    ax6 = plt.subplot(2, 3, 6)
    categories = ['Original', 'Box-Cox']
    skewness_values = [skew_original, skew_boxcox]
    colors = ['steelblue', 'coral']
    bars = ax6.bar(categories, skewness_values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax6.set_ylabel('Skewness', fontsize=12)
    ax6.set_title('Skewness Comparison', fontsize=13, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    ax6.axhline(y=0, color='black', linestyle='--', linewidth=1)
    
    # Add value labels on bars
    for bar, val in zip(bars, skewness_values):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}',
                ha='center', va='bottom' if val > 0 else 'top', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'A_price_transformation.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    return output_path

