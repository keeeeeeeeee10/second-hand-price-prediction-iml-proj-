"""
Helper function to generate OOF predictions and residuals for each fold
This is used for E. Cross-Validation Stability visualization
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from scipy.special import inv_boxcox

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from models import SaleMLP
from train import get_dataloader, test_model
from utils.logger import logger


def infer_cate_dims_from_model(model_path):
    """从模型文件中推断 cate_dims"""
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location='cpu')
    
    model_state = checkpoint['model']
    cate_dims = {}
    
    for key in model_state.keys():
        if 'emb_layer.embedding_layer' in key and '.weight' in key:
            parts = key.split('.')
            if len(parts) >= 3:
                feature_name = parts[2]
                vocab_size = model_state[key].shape[0]
                cate_dims[feature_name] = vocab_size
    
    return cate_dims


def infer_num_dim_from_model(model_path, cate_dims, embedding_dim=4):
    """从模型文件中推断 num_dim"""
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location='cpu')
    
    model_state = checkpoint['model']
    
    if 'mlp.blocks.0.fc.weight' in model_state:
        mlp_input_dim = model_state['mlp.blocks.0.fc.weight'].shape[1]
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
        return num_dim
    elif 'mlp.dnn.0.weight' in model_state:
        mlp_input_dim = model_state['mlp.dnn.0.weight'].shape[1]
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
        return num_dim
    return None


def generate_oof_residuals(
    full_train_df,
    cate_cols_final,
    num_cols_final,
    cate_dims,
    model_config,
    boxcox_lambda,
    boxcox_shift,
    checkpoint_dir='./checkpoints',
    n_folds=5,
    kfold_seed=42,
    device='cuda',
    batch_size=512,
    seed=None
):
    """
    Generate OOF predictions and residuals for each fold
    
    Parameters:
    -----------
    full_train_df : pd.DataFrame
        Full training dataframe (train + val split combined)
    cate_cols_final : list
        Final categorical columns
    num_cols_final : list
        Final numerical columns
    cate_dims : dict
        Category dimensions
    model_config : dict
        Model configuration
    boxcox_lambda : float
        Box-Cox lambda
    boxcox_shift : float
        Box-Cox shift
    checkpoint_dir : str
        Directory containing checkpoints
    n_folds : int
        Number of folds
    kfold_seed : int
        Random seed for KFold (must match training)
    device : str
        Device to use
    batch_size : int
        Batch size
        
    Returns:
    --------
    dict : {
        'fold_residuals': {fold_idx: residuals_array},
        'fold_oof_maes': {fold_idx: mae_value},
        'all_residuals': array of all residuals,
        'all_fold_labels': array of fold labels for each sample
    }
    """
    device = torch.device(device)
    
    # Recreate KFold splits (must use same seed as training)
    # If seed is provided, use it for KFold random_state (for multi-seed scenarios)
    kfold_random_state = seed if seed is not None else kfold_seed
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=kfold_random_state)
    
    # Get price values (Box-Cox transformed)
    y_true_boxcox = full_train_df['price'].values
    
    # Initialize arrays to store OOF predictions
    oof_predictions = np.zeros(len(full_train_df))
    fold_labels = np.zeros(len(full_train_df), dtype=int)
    fold_residuals = {}
    fold_oof_maes = {}
    
    # Process each fold
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(full_train_df)):
        # Handle seed-specific checkpoint paths if seed is provided
        if seed is not None:
            model_path = os.path.join(checkpoint_dir, f'seed_{seed}_fold_{fold_idx}.pth')
            # Fallback to default path if seed-specific doesn't exist
            if not os.path.exists(model_path):
                model_path = os.path.join(checkpoint_dir, f'model_fold_{fold_idx}.pth')
        else:
            model_path = os.path.join(checkpoint_dir, f'model_fold_{fold_idx}.pth')
        
        if not os.path.exists(model_path):
            logger.warning(f"Model file not found: {model_path}, skipping fold {fold_idx}")
            continue
        
        logger.info(f"Processing fold {fold_idx + 1}/{n_folds} for OOF predictions...")
        
        # Infer dimensions from model
        cate_dims_inferred = infer_cate_dims_from_model(model_path)
        num_dim_inferred = infer_num_dim_from_model(
            model_path, cate_dims_inferred, 
            model_config.get('embedding_dim', 16)
        )
        
        if not cate_dims_inferred or num_dim_inferred is None:
            logger.warning(f"Could not infer dimensions from {model_path}, skipping")
            continue
        
        # Load model
        model = SaleMLP(
            cate_dims=cate_dims_inferred, 
            num_dim=num_dim_inferred, 
            config=model_config, 
            num_cols=num_cols_final
        )
        
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(model_path, map_location=device)
        
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(device)
        model.eval()
        
        # Get validation set (out-of-fold samples)
        val_df_fold = full_train_df.iloc[val_idx].reset_index(drop=True)
        
        # Clip category values to valid range
        val_df_fold_clipped = val_df_fold.copy()
        for col in cate_cols_final:
            if col in val_df_fold_clipped.columns and col in cate_dims_inferred:
                max_idx = cate_dims_inferred[col] - 1
                val_df_fold_clipped[col] = val_df_fold_clipped[col].clip(lower=0, upper=max_idx)
                val_df_fold_clipped[col] = val_df_fold_clipped[col].fillna(0).astype(int)
        
        # Create dataloader for validation set
        val_loader = get_dataloader(
            val_df_fold_clipped, cate_cols_final, num_cols_final,
            batch_size=batch_size,
            num_workers=0,
            shuffle=False
        )
        
        # Generate OOF predictions (only for validation samples)
        val_pred_boxcox = test_model(model, val_loader, device=device)
        
        # Store predictions for validation samples
        oof_predictions[val_idx] = val_pred_boxcox
        fold_labels[val_idx] = fold_idx
        
        # Calculate residuals (in Box-Cox space)
        val_y_true = y_true_boxcox[val_idx]
        residuals_boxcox = val_y_true - val_pred_boxcox
        
        # Inverse transform for MAE calculation (original space)
        val_y_true_ori = inv_boxcox(val_y_true, boxcox_lambda) - boxcox_shift
        val_pred_ori = inv_boxcox(val_pred_boxcox, boxcox_lambda) - boxcox_shift
        residuals_ori = val_y_true_ori - val_pred_ori
        
        # Calculate OOF MAE for this fold
        from sklearn.metrics import mean_absolute_error
        fold_mae = mean_absolute_error(val_y_true_ori, val_pred_ori)
        fold_oof_maes[fold_idx] = fold_mae
        
        # Store residuals (in original space for visualization)
        fold_residuals[fold_idx] = residuals_ori
        
        logger.info(f"Fold {fold_idx + 1} OOF MAE: {fold_mae:.4f}")
    
    # Collect all residuals with fold labels
    all_residuals = []
    all_fold_labels_list = []
    for fold_idx, residuals in fold_residuals.items():
        all_residuals.extend(residuals)
        all_fold_labels_list.extend([fold_idx] * len(residuals))
    
    return {
        'fold_residuals': fold_residuals,
        'fold_oof_maes': fold_oof_maes,
        'all_residuals': np.array(all_residuals),
        'all_fold_labels': np.array(all_fold_labels_list)
    }

