"""
B. Feature-Price Relationship Visualization
Visualize relationships between key features and price
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
from statsmodels.nonparametric.smoothers_lowess import lowess

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_feature_price_relationship(train_df, output_dir='./pictures'):
    """
    Plot relationships between key features and price
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        Training dataframe with features and 'price' column
    output_dir : str, default='./pictures'
        Directory to save output figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract price (original, not Box-Cox transformed)
    # If price is Box-Cox transformed, we need original price for visualization
    # For now, assume we have access to original price or can inverse transform
    price_col = 'price'
    if price_col not in train_df.columns:
        raise ValueError(f"Column '{price_col}' not found in dataframe")
    
    price = train_df[price_col].values
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 12))
    
    # 1. car_age_years vs price
    if 'car_age_years' in train_df.columns:
        ax1 = plt.subplot(2, 3, 1)
        car_age = train_df['car_age_years'].values
        
        # Use hexbin for dense data
        hb = ax1.hexbin(car_age, price, gridsize=30, cmap='YlOrRd', mincnt=1)
        ax1.set_xlabel('Car Age (Years)', fontsize=12)
        ax1.set_ylabel('Price', fontsize=12)
        ax1.set_title('Car Age vs Price (Hexbin)', fontsize=13, fontweight='bold')
        
        # Add LOWESS trend line
        valid_mask = ~(np.isnan(car_age) | np.isnan(price))
        if valid_mask.sum() > 100:
            sorted_idx = np.argsort(car_age[valid_mask])
            sorted_age = car_age[valid_mask][sorted_idx]
            sorted_price = price[valid_mask][sorted_idx]
            lowess_result = lowess(sorted_price, sorted_age, frac=0.3, it=3)
            ax1.plot(lowess_result[:, 0], lowess_result[:, 1], 
                    'b-', linewidth=2.5, label='LOWESS Trend', alpha=0.8)
            ax1.legend()
        
        plt.colorbar(hb, ax=ax1, label='Count')
        ax1.grid(True, alpha=0.3)
    
    # 2. kilometer vs price
    if 'kilometer' in train_df.columns:
        ax2 = plt.subplot(2, 3, 2)
        kilometer = train_df['kilometer'].values
        
        # Use hexbin for dense data
        hb = ax2.hexbin(kilometer, price, gridsize=30, cmap='YlGnBu', mincnt=1)
        ax2.set_xlabel('Kilometer', fontsize=12)
        ax2.set_ylabel('Price', fontsize=12)
        ax2.set_title('Kilometer vs Price (Hexbin)', fontsize=13, fontweight='bold')
        
        # Add LOWESS trend line
        valid_mask = ~(np.isnan(kilometer) | np.isnan(price))
        if valid_mask.sum() > 100:
            sorted_idx = np.argsort(kilometer[valid_mask])
            sorted_km = kilometer[valid_mask][sorted_idx]
            sorted_price = price[valid_mask][sorted_idx]
            lowess_result = lowess(sorted_price, sorted_km, frac=0.3, it=3)
            ax2.plot(lowess_result[:, 0], lowess_result[:, 1], 
                    'r-', linewidth=2.5, label='LOWESS Trend', alpha=0.8)
            ax2.legend()
        
        plt.colorbar(hb, ax=ax2, label='Count')
        ax2.grid(True, alpha=0.3)
    
    # 3. log_power vs price (if exists)
    if 'log_power' in train_df.columns:
        ax3 = plt.subplot(2, 3, 3)
        log_power = train_df['log_power'].values
        
        # Use scatter with transparency
        valid_mask = ~(np.isnan(log_power) | np.isnan(price))
        ax3.scatter(log_power[valid_mask], price[valid_mask], 
                   alpha=0.3, s=10, color='steelblue', edgecolors='none')
        
        # Add LOWESS trend line
        if valid_mask.sum() > 100:
            sorted_idx = np.argsort(log_power[valid_mask])
            sorted_log_power = log_power[valid_mask][sorted_idx]
            sorted_price = price[valid_mask][sorted_idx]
            lowess_result = lowess(sorted_price, sorted_log_power, frac=0.3, it=3)
            ax3.plot(lowess_result[:, 0], lowess_result[:, 1], 
                    'r-', linewidth=2.5, label='LOWESS Trend', alpha=0.8)
            ax3.legend()
        
        ax3.set_xlabel('Log Power', fontsize=12)
        ax3.set_ylabel('Price', fontsize=12)
        ax3.set_title('Log Power vs Price', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3)
    
    # 4. log_kilometer vs price (if exists)
    if 'log_kilometer' in train_df.columns:
        ax4 = plt.subplot(2, 3, 4)
        log_kilometer = train_df['log_kilometer'].values
        
        # Use scatter with transparency
        valid_mask = ~(np.isnan(log_kilometer) | np.isnan(price))
        ax4.scatter(log_kilometer[valid_mask], price[valid_mask], 
                   alpha=0.3, s=10, color='coral', edgecolors='none')
        
        # Add LOWESS trend line
        if valid_mask.sum() > 100:
            sorted_idx = np.argsort(log_kilometer[valid_mask])
            sorted_log_km = log_kilometer[valid_mask][sorted_idx]
            sorted_price = price[valid_mask][sorted_idx]
            lowess_result = lowess(sorted_price, sorted_log_km, frac=0.3, it=3)
            ax4.plot(lowess_result[:, 0], lowess_result[:, 1], 
                    'b-', linewidth=2.5, label='LOWESS Trend', alpha=0.8)
            ax4.legend()
        
        ax4.set_xlabel('Log Kilometer', fontsize=12)
        ax4.set_ylabel('Price', fontsize=12)
        ax4.set_title('Log Kilometer vs Price', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3)
    
    # 5. power vs price (original, for comparison)
    if 'power' in train_df.columns:
        ax5 = plt.subplot(2, 3, 5)
        power = train_df['power'].values
        
        # Use hexbin for dense data
        valid_mask = ~(np.isnan(power) | np.isnan(price))
        if valid_mask.sum() > 0:
            hb = ax5.hexbin(power[valid_mask], price[valid_mask], 
                           gridsize=30, cmap='viridis', mincnt=1)
            
            # Add LOWESS trend line
            if valid_mask.sum() > 100:
                sorted_idx = np.argsort(power[valid_mask])
                sorted_power = power[valid_mask][sorted_idx]
                sorted_price = price[valid_mask][sorted_idx]
                lowess_result = lowess(sorted_price, sorted_power, frac=0.3, it=3)
                ax5.plot(lowess_result[:, 0], lowess_result[:, 1], 
                        'y-', linewidth=2.5, label='LOWESS Trend', alpha=0.8)
                ax5.legend()
            
            plt.colorbar(hb, ax=ax5, label='Count')
        
        ax5.set_xlabel('Power (Original)', fontsize=12)
        ax5.set_ylabel('Price', fontsize=12)
        ax5.set_title('Power vs Price (Original)', fontsize=13, fontweight='bold')
        ax5.grid(True, alpha=0.3)
    
    # 6. Comparison: original vs log-transformed features
    if 'power' in train_df.columns and 'log_power' in train_df.columns:
        ax6 = plt.subplot(2, 3, 6)
        
        # Calculate correlation
        power_corr = np.corrcoef(train_df['power'].fillna(0), price)[0, 1]
        log_power_corr = np.corrcoef(train_df['log_power'].fillna(0), price)[0, 1]
        
        features = ['Power\n(Original)', 'Log Power']
        correlations = [power_corr, log_power_corr]
        colors = ['steelblue', 'coral']
        
        bars = ax6.bar(features, correlations, color=colors, alpha=0.7, 
                      edgecolor='black', linewidth=1.5)
        ax6.set_ylabel('Correlation with Price', fontsize=12)
        ax6.set_title('Feature-Price Correlation Comparison', fontsize=13, fontweight='bold')
        ax6.grid(True, alpha=0.3, axis='y')
        ax6.axhline(y=0, color='black', linestyle='--', linewidth=1)
        
        # Add value labels on bars
        for bar, val in zip(bars, correlations):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}',
                    ha='center', va='bottom' if val > 0 else 'top', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'B_feature_price_relationship.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    return output_path

