"""
C. Data Cleaning Visualization
Visualize data cleaning steps and their impact
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def plot_data_cleaning(train_df_original, train_df_cleaned, output_dir='./pictures'):
    """
    Plot data cleaning steps and their impact
    
    Parameters:
    -----------
    train_df_original : pd.DataFrame
        Original training dataframe before cleaning
    train_df_cleaned : pd.DataFrame
        Training dataframe after cleaning
    output_dir : str, default='./pictures'
        Directory to save output figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(18, 10))
    
    # 1. Power clip before/after comparison (boxplot)
    if 'power' in train_df_original.columns and 'power' in train_df_cleaned.columns:
        ax1 = plt.subplot(2, 3, 1)
        
        power_before = train_df_original['power'].values
        power_after = train_df_cleaned['power'].values
        
        # Calculate percentiles
        percentiles = [50, 90, 99]
        p_before = [np.percentile(power_before[~np.isnan(power_before)], p) for p in percentiles]
        p_after = [np.percentile(power_after[~np.isnan(power_after)], p) for p in percentiles]
        
        # Plot boxplot comparison
        bp = ax1.boxplot([power_before[~np.isnan(power_before)], 
                          power_after[~np.isnan(power_after)]],
                         labels=['Before Clip', 'After Clip'],
                         patch_artist=True, widths=0.6)
        
        colors = ['lightblue', 'lightcoral']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax1.set_ylabel('Power', fontsize=12)
        ax1.set_title('Power Distribution: Before vs After Clip', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add percentile annotations
        ax1.text(1, p_before[2], f'P99: {p_before[2]:.1f}', 
                ha='center', va='bottom', fontsize=9, color='blue')
        ax1.text(2, p_after[2], f'P99: {p_after[2]:.1f}', 
                ha='center', va='bottom', fontsize=9, color='red')
    
    # 2. Power percentiles comparison (line plot)
    if 'power' in train_df_original.columns and 'power' in train_df_cleaned.columns:
        ax2 = plt.subplot(2, 3, 2)
        
        power_before = train_df_original['power'].values
        power_after = train_df_cleaned['power'].values
        
        percentiles = np.arange(0, 101, 1)
        p_before = [np.percentile(power_before[~np.isnan(power_before)], p) for p in percentiles]
        p_after = [np.percentile(power_after[~np.isnan(power_after)], p) for p in percentiles]
        
        ax2.plot(percentiles, p_before, 'b-', linewidth=2, label='Before Clip', alpha=0.7)
        ax2.plot(percentiles, p_after, 'r-', linewidth=2, label='After Clip', alpha=0.7)
        ax2.axvline(x=99, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='P99')
        ax2.axvline(x=90, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='P90')
        ax2.axvline(x=50, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='P50')
        
        ax2.set_xlabel('Percentile', fontsize=12)
        ax2.set_ylabel('Power Value', fontsize=12)
        ax2.set_title('Power Percentiles: Before vs After Clip', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # 3. Seller removal impact
    if 'seller' in train_df_original.columns:
        ax3 = plt.subplot(2, 3, 3)
        
        # Count seller values
        seller_counts = train_df_original['seller'].value_counts().sort_index()
        seller_removed = (train_df_original['seller'] == 1).sum()
        total_before = len(train_df_original)
        total_after = len(train_df_cleaned)
        removal_rate = seller_removed / total_before * 100
        
        # Bar chart
        categories = ['Seller=0', 'Seller=1\n(Removed)']
        counts = [seller_counts.get(0, 0), seller_removed]
        colors_bar = ['steelblue', 'coral']
        
        bars = ax3.bar(categories, counts, color=colors_bar, alpha=0.7, 
                      edgecolor='black', linewidth=1.5)
        ax3.set_ylabel('Sample Count', fontsize=12)
        ax3.set_title(f'Seller Removal Impact\n(Removed: {removal_rate:.2f}%)', 
                     fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, val in zip(bars, counts):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val}\n({val/total_before*100:.1f}%)',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Price distribution before/after seller removal
    if 'price' in train_df_original.columns and 'price' in train_df_cleaned.columns:
        ax4 = plt.subplot(2, 3, 4)
        
        price_before = train_df_original['price'].values
        price_after = train_df_cleaned['price'].values
        
        ax4.hist(price_before, bins=50, density=True, alpha=0.6, 
                color='steelblue', label='Before Removal')
        ax4.hist(price_after, bins=50, density=True, alpha=0.6, 
                color='coral', label='After Removal')
        ax4.set_xlabel('Price', fontsize=12)
        ax4.set_ylabel('Density', fontsize=12)
        ax4.set_title('Price Distribution: Before vs After Seller Removal', 
                     fontsize=13, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    # 5. Summary statistics comparison
    ax5 = plt.subplot(2, 3, 5)
    
    if 'price' in train_df_original.columns and 'price' in train_df_cleaned.columns:
        stats_before = {
            'Mean': train_df_original['price'].mean(),
            'Median': train_df_original['price'].median(),
            'Std': train_df_original['price'].std(),
            'Min': train_df_original['price'].min(),
            'Max': train_df_original['price'].max()
        }
        stats_after = {
            'Mean': train_df_cleaned['price'].mean(),
            'Median': train_df_cleaned['price'].median(),
            'Std': train_df_cleaned['price'].std(),
            'Min': train_df_cleaned['price'].min(),
            'Max': train_df_cleaned['price'].max()
        }
        
        x = np.arange(len(stats_before))
        width = 0.35
        
        bars1 = ax5.bar(x - width/2, list(stats_before.values()), width, 
                      label='Before', color='steelblue', alpha=0.7)
        bars2 = ax5.bar(x + width/2, list(stats_after.values()), width, 
                      label='After', color='coral', alpha=0.7)
        
        ax5.set_xlabel('Statistics', fontsize=12)
        ax5.set_ylabel('Price Value', fontsize=12)
        ax5.set_title('Price Statistics: Before vs After Cleaning', fontsize=13, fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels(list(stats_before.keys()))
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Data size reduction
    ax6 = plt.subplot(2, 3, 6)
    
    sizes = [len(train_df_original), len(train_df_cleaned)]
    labels = ['Before Cleaning', 'After Cleaning']
    colors_pie = ['steelblue', 'coral']
    
    wedges, texts, autotexts = ax6.pie(sizes, labels=labels, colors=colors_pie, 
                                       autopct='%1.1f%%', startangle=90,
                                       textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax6.set_title(f'Data Size Reduction\n({len(train_df_original)} → {len(train_df_cleaned)} samples)', 
                 fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'C_data_cleaning.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    return output_path

