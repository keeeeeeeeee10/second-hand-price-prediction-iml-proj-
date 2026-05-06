"""
Standalone script to generate G. Feature Importance visualization
This script calculates permutation importance and generates the visualization
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from scipy.special import inv_boxcox

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from visualize.visualize_feature_importance import calculate_permutation_importance, plot_feature_importance
from visualize.generate_d_from_checkpoints import feature_engineering, infer_cate_dims_from_model, infer_num_dim_from_model
from models import SaleMLP
from train import get_dataloader, test_model
from utils.logger import logger


def main():
    """主函数：计算特征重要性并生成可视化"""
    logger.info("=" * 60)
    logger.info("Generating G. Feature Importance visualization")
    logger.info("=" * 60)
    
    # ========== 配置 ==========
    config = {
        'train_path': '/data/luxk/iml_deep_learning_baseline/used_car_train_20200313.csv',
        'test_path': '/data/luxk/iml_deep_learning_baseline/used_car_testB_20200421.csv',
        'cate_cols': ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'notRepairedDamage'],
        'num_cols': ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'],
        'mlp_config': {
            'embedding_dim': 16,
            'hidden_units': [512, 256, 128, 64],
            'dropout_rates': 0.1,
            'batch_norm': False,
            'mlp_type': 'residual',
            'activation': 'GELU',
            'use_layer_norm': True,
        },
        'batch_size': 512,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_dir': './checkpoints',
        'output_dir': './pictures',
        'n_repeats': 5,  # Number of permutations per feature
        'top_k': 20,  # Top-K features to display
    }
    
    device = torch.device(config['device'])
    logger.info(f"Using device: {device}")
    
    # ========== 1. 加载数据 ==========
    logger.info("Loading data...")
    train_df = pd.read_csv(config['train_path'], sep=' ')
    test_df = pd.read_csv(config['test_path'], sep=' ')
    
    # ========== 2. 特征工程 ==========
    logger.info("Performing feature engineering...")
    train_df_processed, test_df_processed, vocab_map, stats, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering(
        train_df, test_df, config['cate_cols'], config['num_cols']
    )
    
    if boxcox_lambda is None:
        logger.error("Box-Cox lambda is None. Cannot proceed.")
        return
    
    logger.info(f"Box-Cox lambda: {boxcox_lambda}, shift: {boxcox_shift}")
    
    # ========== 3. 划分训练集和验证集 ==========
    logger.info("Splitting data...")
    train_df_split, val_df_split = train_test_split(
        train_df_processed,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    # Get true target values (in original space)
    y_true_ori = inv_boxcox(val_df_split['price'].values, boxcox_lambda) - boxcox_shift
    
    # ========== 4. 加载模型 ==========
    logger.info("Loading model from checkpoint...")
    model_save_dir = config['model_save_dir']
    
    # Try to load the first available model (or use best fold)
    model_path = None
    for fold_idx in range(5):
        candidate_path = os.path.join(model_save_dir, f'model_fold_{fold_idx}.pth')
        if os.path.exists(candidate_path):
            model_path = candidate_path
            logger.info(f"Using model from fold {fold_idx}")
            break
    
    if model_path is None:
        logger.error("No model checkpoint found!")
        return
    
    # Infer dimensions
    cate_dims_inferred = infer_cate_dims_from_model(model_path)
    num_dim_inferred = infer_num_dim_from_model(
        model_path, cate_dims_inferred, 
        config['mlp_config'].get('embedding_dim', 16)
    )
    
    if not cate_dims_inferred or num_dim_inferred is None:
        logger.error("Could not infer model dimensions!")
        return
    
    # Load model
    model = SaleMLP(
        cate_dims=cate_dims_inferred, 
        num_dim=num_dim_inferred, 
        config=config['mlp_config'], 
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
    
    # ========== 5. 计算特征重要性 ==========
    logger.info("Calculating permutation importance...")
    logger.info(f"This may take a while (n_repeats={config['n_repeats']}, {len(cate_cols_final + num_cols_final)} features)...")
    
    # Clip categorical features
    val_df_clipped = val_df_split.copy()
    for col in cate_cols_final:
        if col in val_df_clipped.columns and col in cate_dims_inferred:
            max_idx = cate_dims_inferred[col] - 1
            val_df_clipped[col] = val_df_clipped[col].clip(lower=0, upper=max_idx)
            val_df_clipped[col] = val_df_clipped[col].fillna(0).astype(int)
    
    feature_importance, baseline_mae = calculate_permutation_importance(
        model=model,
        val_df=val_df_clipped,
        cate_cols=cate_cols_final,
        num_cols=num_cols_final,
        y_true=y_true_ori,
        boxcox_lambda=boxcox_lambda,
        boxcox_shift=boxcox_shift,
        device=device,
        batch_size=config['batch_size'],
        n_repeats=config['n_repeats'],
        random_state=42
    )
    
    logger.info(f"Baseline MAE: {baseline_mae:.4f}")
    logger.info(f"Calculated importance for {len(feature_importance)} features")
    
    # ========== 6. 生成可视化 ==========
    logger.info("Generating feature importance visualization...")
    plot_feature_importance(
        feature_importance=feature_importance,
        baseline_mae=baseline_mae,
        top_k=config['top_k'],
        output_dir=config['output_dir']
    )
    
    logger.info("Feature importance visualization (G) generated successfully!")
    logger.info(f"Saved to: {os.path.join(config['output_dir'], 'G_feature_importance.png')}")


if __name__ == "__main__":
    main()

