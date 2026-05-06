"""
Standalone script to generate H. Ablation Study visualization
This script runs training with incremental feature sets and generates the visualization
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error
from scipy.special import inv_boxcox

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from visualize.visualize_ablation_study import plot_ablation_study
from features import add_time_features, encode_categories, process_numerical
from models import SaleMLP
from train.train_mlp import train_mlp
from utils.logger import logger


def preprocess_data(df, train_mask=None):
    """数据预处理"""
    if 'SaleID' in df.columns:
        df = df.drop(columns=['SaleID'])
    
    if train_mask is not None and train_mask.sum() > 0 and 'seller' in df.columns:
        df = df[~((train_mask) & (df['seller'] == 1))].reset_index(drop=True)
        train_mask = df['price'].notna()
    
    if 'power' in df.columns:
        df.loc[df['power'] > 600, 'power'] = 600
    
    if 'notRepairedDamage' in df.columns:
        df['notRepairedDamage'] = pd.to_numeric(df['notRepairedDamage'], errors='coerce')
    
    return df


def feature_engineering_ablation(
    train_df, 
    test_df, 
    cate_cols, 
    num_cols,
    include_time_features=False,
    include_log_features=False,
    include_per_year_features=False,
    include_name_freq=False,
    apply_boxcox=False
):
    """
    特征工程（支持消融实验）
    
    Parameters:
    -----------
    include_time_features : bool
        Whether to add time features
    include_log_features : bool
        Whether to add log_power and log_kilometer
    include_per_year_features : bool
        Whether to add power_per_year and km_per_year
    include_name_freq : bool
        Whether to include name_freq feature
    apply_boxcox : bool
        Whether to apply Box-Cox transformation to target
    """
    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    train_mask = df['price'].notna()
    
    # Preprocess
    df = preprocess_data(df, train_mask)
    train_mask = df['price'].notna()
    
    cate_cols_updated = [col for col in cate_cols if col in df.columns]
    num_cols_updated = [col for col in num_cols if col in df.columns]
    
    # Time features
    if include_time_features and 'regDate' in df.columns and 'creatDate' in df.columns:
        df = add_time_features(df)
        if 'car_age_years' in df.columns:
            num_cols_updated.append('car_age_years')
            num_cols_updated.append('car_age_days')
    
    # Log features
    if include_log_features:
        if 'power' in df.columns:
            df['log_power'] = np.log1p(df['power'].clip(lower=0))
            num_cols_updated.append('log_power')
        if 'kilometer' in df.columns:
            df['log_kilometer'] = np.log1p(df['kilometer'].clip(lower=0))
            num_cols_updated.append('log_kilometer')
    
    # Per-year features
    if include_per_year_features:
        if 'power' in df.columns and 'car_age_years' in df.columns:
            df['power_per_year'] = df['power'] / (df['car_age_years'] + 0.1)
            num_cols_updated.append('power_per_year')
        if 'kilometer' in df.columns and 'car_age_years' in df.columns:
            df['km_per_year'] = df['kilometer'] / (df['car_age_years'] + 0.1)
            num_cols_updated.append('km_per_year')
    
    # Categorical encoding
    df, vocab_map = encode_categories(df, cate_cols_updated)
    
    # Name frequency
    if include_name_freq and 'name_freq' in df.columns:
        num_cols_updated.append('name_freq')
    
    # Numerical processing
    df, stats = process_numerical(df, num_cols_updated, stats=None, method='minmax')
    
    # Box-Cox transformation
    boxcox_lambda = None
    boxcox_shift = 1
    if apply_boxcox and 'price' in df.columns:
        from scipy import stats as scipy_stats
        price_series = df.loc[train_mask, 'price'].copy() + 1
        try:
            _, boxcox_lambda = scipy_stats.boxcox(price_series)
            df.loc[train_mask, 'price'] = scipy_stats.boxcox(price_series, lmbda=boxcox_lambda)
        except:
            pass
    
    train_df_processed = df[train_mask].reset_index(drop=True)
    test_df_processed = df[~train_mask].reset_index(drop=True)
    
    cate_dims = {}
    for col in cate_cols_updated:
        if col in vocab_map:
            cate_dims[col] = vocab_map[col]['vocab_size']
    
    return train_df_processed, test_df_processed, cate_cols_updated, num_cols_updated, cate_dims, boxcox_lambda, boxcox_shift


def train_single_config(
    train_df_split,
    val_df_split,
    cate_cols,
    num_cols,
    cate_dims,
    boxcox_lambda,
    boxcox_shift,
    config_name,
    mlp_config,
    device='cuda:1',  # 默认使用4090
    batch_size=1024,  # 增大batch size
    epochs=50,
    n_folds=5,
    kfold_seed=42
):
    """训练单个配置并返回验证MAE"""
    logger.info(f"Training configuration: {config_name}")
    
    # Merge train and val for KFold
    full_df = pd.concat([train_df_split, val_df_split], axis=0).reset_index(drop=True)
    
    # KFold training
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=kfold_seed)
    
    fold_maes = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(full_df)):
        train_fold = full_df.iloc[train_idx].reset_index(drop=True)
        val_fold = full_df.iloc[val_idx].reset_index(drop=True)
        
        # Prepare config for train_mlp
        train_config = {
            'cate_cols': cate_cols,
            'num_cols': num_cols,
            'cate_dims': cate_dims,
            'model_config': mlp_config,
            'batch_size': batch_size,
            'epochs': epochs,
            'lr': 0.001,
            'weight_decay': 1e-5,
            'device': device,
            'early_stopping_patience': 10,
            'early_stopping_min_delta': 1e-6,
            'use_kfold': False,  # We're doing KFold manually
        }
        
        # Quick training (use existing train_mlp function)
        try:
            result = train_mlp(train_fold, val_fold, train_config)
            # train_mlp returns: (best_model, val_mae, None, None, None) for non-KFold mode
            if len(result) >= 2:
                model, val_mae = result[0], result[1]
                if val_mae is not None and not np.isnan(val_mae) and val_mae != float('inf'):
                    fold_maes.append(val_mae)
                    logger.info(f"Fold {fold_idx} completed with Val MAE: {val_mae:.4f}")
                else:
                    logger.warning(f"Fold {fold_idx} returned invalid MAE: {val_mae}")
            else:
                logger.warning(f"Fold {fold_idx} returned unexpected result: {len(result)} values")
        except Exception as e:
            logger.warning(f"Fold {fold_idx} training failed: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Filter out None and NaN values
    fold_maes = [mae for mae in fold_maes if mae is not None and not np.isnan(mae)]
    
    if len(fold_maes) == 0:
        logger.error(f"No successful folds for {config_name}")
        return None
    
    avg_mae = np.mean(fold_maes)
    logger.info(f"{config_name} - Average Val MAE: {avg_mae:.4f} (from {len(fold_maes)} folds)")
    
    return avg_mae


def main():
    """主函数：运行消融实验并生成可视化"""
    logger.info("=" * 60)
    logger.info("Generating H. Ablation Study visualization")
    logger.info("=" * 60)
    
    # ========== GPU检测和配置 ==========
    # 检查可用的GPU
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        logger.info(f"Found {gpu_count} GPU(s)")
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            logger.info(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # 优先使用4090（GPU 1），如果不存在则使用GPU 0
        if gpu_count > 1:
            target_gpu = 1  # 4090
            logger.info(f"Using GPU {target_gpu} (RTX 4090)")
        else:
            target_gpu = 0
            logger.info(f"Using GPU {target_gpu}")
        device_str = f'cuda:{target_gpu}'
    else:
        device_str = 'cpu'
        logger.warning("CUDA not available, using CPU")
    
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
        'batch_size': 1024,  # 增大batch size（4090有24GB显存，可以支持更大的batch）
        'device': device_str,  # 使用上面检测到的设备
        'output_dir': './pictures',
        'epochs': 30,  # Reduced epochs for faster ablation study
        'n_folds': 5,
        'kfold_seed': 42,
    }
    
    device = torch.device(config['device'])
    logger.info(f"Using device: {device}")
    
    # ========== 1. 加载数据 ==========
    logger.info("Loading data...")
    train_df = pd.read_csv(config['train_path'], sep=' ')
    test_df = pd.read_csv(config['test_path'], sep=' ')
    
    # ========== 2. 运行消融实验 ==========
    ablation_results = {}
    
    # Baseline: num + cate only
    logger.info("\n" + "="*60)
    logger.info("Baseline: Original num + cate features")
    logger.info("="*60)
    train_df_proc, test_df_proc, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering_ablation(
        train_df, test_df, config['cate_cols'], config['num_cols'],
        include_time_features=False,
        include_log_features=False,
        include_per_year_features=False,
        include_name_freq=False,
        apply_boxcox=False
    )
    
    train_df_split, val_df_split = train_test_split(
        train_df_proc, test_size=0.2, random_state=42, shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    baseline_mae = train_single_config(
        train_df_split, val_df_split, cate_cols_final, num_cols_final, cate_dims,
        boxcox_lambda, boxcox_shift, "Baseline (num+cate)",
        config['mlp_config'], device, config['batch_size'], 
        config['epochs'], config['n_folds'], config['kfold_seed']
    )
    if baseline_mae is not None:
        ablation_results['Baseline (num+cate)'] = baseline_mae
    
    # + Time Features
    logger.info("\n" + "="*60)
    logger.info("Adding: Time Features")
    logger.info("="*60)
    train_df_proc, test_df_proc, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering_ablation(
        train_df, test_df, config['cate_cols'], config['num_cols'],
        include_time_features=True,
        include_log_features=False,
        include_per_year_features=False,
        include_name_freq=False,
        apply_boxcox=False
    )
    train_df_split, val_df_split = train_test_split(
        train_df_proc, test_size=0.2, random_state=42, shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    mae = train_single_config(
        train_df_split, val_df_split, cate_cols_final, num_cols_final, cate_dims,
        boxcox_lambda, boxcox_shift, "+ Time Features",
        config['mlp_config'], device, config['batch_size'],
        config['epochs'], config['n_folds'], config['kfold_seed']
    )
    if mae is not None:
        ablation_results['+ Time Features'] = mae
    
    # + Log Features
    logger.info("\n" + "="*60)
    logger.info("Adding: Log Features")
    logger.info("="*60)
    train_df_proc, test_df_proc, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering_ablation(
        train_df, test_df, config['cate_cols'], config['num_cols'],
        include_time_features=True,
        include_log_features=True,
        include_per_year_features=False,
        include_name_freq=False,
        apply_boxcox=False
    )
    train_df_split, val_df_split = train_test_split(
        train_df_proc, test_size=0.2, random_state=42, shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    mae = train_single_config(
        train_df_split, val_df_split, cate_cols_final, num_cols_final, cate_dims,
        boxcox_lambda, boxcox_shift, "+ Log Features",
        config['mlp_config'], device, config['batch_size'],
        config['epochs'], config['n_folds'], config['kfold_seed']
    )
    if mae is not None:
        ablation_results['+ Log Features'] = mae
    
    # + Per-Year Features
    logger.info("\n" + "="*60)
    logger.info("Adding: Per-Year Features")
    logger.info("="*60)
    train_df_proc, test_df_proc, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering_ablation(
        train_df, test_df, config['cate_cols'], config['num_cols'],
        include_time_features=True,
        include_log_features=True,
        include_per_year_features=True,
        include_name_freq=False,
        apply_boxcox=False
    )
    train_df_split, val_df_split = train_test_split(
        train_df_proc, test_size=0.2, random_state=42, shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    mae = train_single_config(
        train_df_split, val_df_split, cate_cols_final, num_cols_final, cate_dims,
        boxcox_lambda, boxcox_shift, "+ Per-Year Features",
        config['mlp_config'], device, config['batch_size'],
        config['epochs'], config['n_folds'], config['kfold_seed']
    )
    if mae is not None:
        ablation_results['+ Per-Year Features'] = mae
    
    # + Name Freq
    logger.info("\n" + "="*60)
    logger.info("Adding: Name Frequency")
    logger.info("="*60)
    train_df_proc, test_df_proc, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering_ablation(
        train_df, test_df, config['cate_cols'], config['num_cols'],
        include_time_features=True,
        include_log_features=True,
        include_per_year_features=True,
        include_name_freq=True,
        apply_boxcox=False
    )
    train_df_split, val_df_split = train_test_split(
        train_df_proc, test_size=0.2, random_state=42, shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    mae = train_single_config(
        train_df_split, val_df_split, cate_cols_final, num_cols_final, cate_dims,
        boxcox_lambda, boxcox_shift, "+ Name Freq",
        config['mlp_config'], device, config['batch_size'],
        config['epochs'], config['n_folds'], config['kfold_seed']
    )
    if mae is not None:
        ablation_results['+ Name Freq'] = mae
    
    # + Box-Cox Target
    logger.info("\n" + "="*60)
    logger.info("Adding: Box-Cox Target Transformation")
    logger.info("="*60)
    train_df_proc, test_df_proc, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering_ablation(
        train_df, test_df, config['cate_cols'], config['num_cols'],
        include_time_features=True,
        include_log_features=True,
        include_per_year_features=True,
        include_name_freq=True,
        apply_boxcox=True
    )
    train_df_split, val_df_split = train_test_split(
        train_df_proc, test_size=0.2, random_state=42, shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    mae = train_single_config(
        train_df_split, val_df_split, cate_cols_final, num_cols_final, cate_dims,
        boxcox_lambda, boxcox_shift, "+ Box-Cox Target",
        config['mlp_config'], device, config['batch_size'],
        config['epochs'], config['n_folds'], config['kfold_seed']
    )
    if mae is not None:
        ablation_results['+ Box-Cox Target'] = mae
    
    # ========== 3. 生成可视化 ==========
    logger.info("\n" + "="*60)
    logger.info("Generating ablation study visualization...")
    logger.info("="*60)
    
    if len(ablation_results) > 0:
        plot_ablation_study(
            ablation_results=ablation_results,
            output_dir=config['output_dir']
        )
        logger.info("Ablation study visualization (H) generated successfully!")
        logger.info(f"Saved to: {os.path.join(config['output_dir'], 'H_ablation_study.png')}")
    else:
        logger.error("No ablation results to visualize!")


if __name__ == "__main__":
    main()

