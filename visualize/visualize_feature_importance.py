"""
G. Feature Importance Visualization
Using Permutation Importance to identify the most important features
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import mean_absolute_error
from scipy.special import inv_boxcox

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def calculate_permutation_importance(
    model,
    val_df,
    cate_cols,
    num_cols,
    y_true,
    boxcox_lambda,
    boxcox_shift,
    device='cuda',
    batch_size=512,
    n_repeats=5,
    random_state=42
):
    """
    Calculate permutation importance for features
    
    Parameters:
    -----------
    model : torch.nn.Module
        Trained model
    val_df : pd.DataFrame
        Validation dataframe
    cate_cols : list
        Categorical columns
    num_cols : list
        Numerical columns
    y_true : np.ndarray
        True target values (in original space, before Box-Cox)
    boxcox_lambda : float
        Box-Cox lambda
    boxcox_shift : float
        Box-Cox shift
    device : str
        Device to use
    batch_size : int
        Batch size
    n_repeats : int
        Number of times to permute each feature
    random_state : int
        Random seed
        
    Returns:
    --------
    dict : {feature_name: importance_score}
    """
    from train import get_dataloader, test_model
    
    device = torch.device(device)
    model.eval()
    
    # Get baseline prediction
    val_loader = get_dataloader(
        val_df, cate_cols, num_cols,
        batch_size=batch_size,
        num_workers=0,
        shuffle=False
    )
    
    baseline_pred_boxcox = test_model(model, val_loader, device=device)
    baseline_pred_ori = inv_boxcox(baseline_pred_boxcox, boxcox_lambda) - boxcox_shift
    baseline_mae = mean_absolute_error(y_true, baseline_pred_ori)
    
    # Calculate importance for each feature
    feature_importance = {}
    
    # All features (categorical + numerical)
    all_features = cate_cols + num_cols
    
    np.random.seed(random_state)
    
    for feature in all_features:
        if feature not in val_df.columns:
            continue
            
        importance_scores = []
        
        for repeat in range(n_repeats):
            # Create permuted dataframe
            val_df_permuted = val_df.copy()
            
            # Permute the feature
            permuted_values = val_df_permuted[feature].values.copy()
            np.random.shuffle(permuted_values)
            val_df_permuted[feature] = permuted_values
            
            # Clip categorical features if needed
            if feature in cate_cols:
                # Get max value from original data
                max_val = val_df[feature].max()
                val_df_permuted[feature] = val_df_permuted[feature].clip(lower=0, upper=max_val)
            
            # Get prediction with permuted feature
            val_loader_permuted = get_dataloader(
                val_df_permuted, cate_cols, num_cols,
                batch_size=batch_size,
                num_workers=0,
                shuffle=False
            )
            
            permuted_pred_boxcox = test_model(model, val_loader_permuted, device=device)
            permuted_pred_ori = inv_boxcox(permuted_pred_boxcox, boxcox_lambda) - boxcox_shift
            permuted_mae = mean_absolute_error(y_true, permuted_pred_ori)
            
            # Importance = increase in MAE (higher is more important)
            importance = permuted_mae - baseline_mae
            importance_scores.append(importance)
        
        # Average importance across repeats
        feature_importance[feature] = np.mean(importance_scores)
    
    return feature_importance, baseline_mae


def plot_feature_importance(
    feature_importance,
    baseline_mae=None,
    top_k=20,
    output_dir='./pictures'
):
    """
    Plot feature importance (Top-K features)
    
    Parameters:
    -----------
    feature_importance : dict
        Dictionary of {feature_name: importance_score}
    baseline_mae : float, optional
        Baseline MAE for reference
    top_k : int, default=20
        Number of top features to display
    output_dir : str, default='./pictures'
        Directory to save output figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Sort features by importance
    sorted_features = sorted(
        feature_importance.items(), 
        key=lambda x: x[1], 
        reverse=True
    )
    
    # Get top-K features
    top_features = sorted_features[:top_k]
    feature_names = [f[0] for f in top_features]
    importance_scores = [f[1] for f in top_features]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create horizontal bar plot
    y_pos = np.arange(len(feature_names))
    colors = sns.color_palette("husl", len(feature_names))
    
    bars = ax.barh(y_pos, importance_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for i, (bar, score) in enumerate(zip(bars, importance_scores)):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
                f'{score:.4f}',
                ha='left' if width >= 0 else 'right',
                va='center', fontsize=9, fontweight='bold')
    
    # Set labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_names, fontsize=10)
    ax.set_xlabel('Permutation Importance (MAE Increase)', fontsize=12, fontweight='bold')
    ax.set_title(f'Top-{top_k} Feature Importance (Permutation Importance)', 
                fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add baseline MAE annotation if provided
    if baseline_mae is not None:
        textstr = f'Baseline MAE: {baseline_mae:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props, fontweight='bold')
    
    # Invert y-axis to show highest importance at top
    ax.invert_yaxis()
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(output_dir, 'G_feature_importance.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()
    
    # Also save importance scores to CSV
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    })
    csv_path = os.path.join(output_dir, 'G_feature_importance.csv')
    importance_df.to_csv(csv_path, index=False)
    print(f"Saved importance scores to: {csv_path}")
    
    return output_path

