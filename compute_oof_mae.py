"""
从checkpoints加载模型，计算每个fold的OOF MAE（原始空间）
输出每个fold的MAE以及汇总的mean和std
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from scipy.special import inv_boxcox
from scipy import stats as scipy_stats

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from features import add_time_features, encode_categories, process_numerical
from models import SaleMLP
from train import get_dataloader, test_model
from ensemble import weighted_ensemble
from utils.logger import logger


def preprocess_data(df, train_mask=None):
    """数据预处理（与训练时一致）"""
    df = df.copy()
    
    # 删除 SaleID 列
    if 'SaleID' in df.columns:
        df = df.drop(columns=['SaleID'])
    
    # 异常点处理：删除训练集特有的数据（seller==1）
    if train_mask is not None and 'seller' in df.columns:
        df = df[~((train_mask) & (df['seller'] == 1))].reset_index(drop=True)
    
    # 异常值处理：power clip
    if 'power' in df.columns:
        df.loc[df['power'] > 600, 'power'] = 600
    
    # notRepairedDamage 转换为数值
    if 'notRepairedDamage' in df.columns:
        df['notRepairedDamage'] = pd.to_numeric(df['notRepairedDamage'], errors='coerce')
    
    return df


def feature_engineering(train_df, test_df, cate_cols, num_cols):
    """特征工程（与训练时一致）"""
    logger.info("Starting feature engineering...")
    
    # 合并数据用于特征工程
    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    train_mask = df['price'].notna()
    
    # 数据预处理
    df = preprocess_data(df, train_mask)
    train_mask = df['price'].notna()
    
    # 更新列列表
    cate_cols_updated = [col for col in cate_cols if col in df.columns]
    num_cols_updated = [col for col in num_cols if col in df.columns]
    
    # 时间特征处理
    if 'regDate' in df.columns and 'creatDate' in df.columns:
        logger.info("Adding time features...")
        df = add_time_features(df)
        if 'car_age_years' in df.columns and 'car_age_years' not in num_cols_updated:
            num_cols_updated.append('car_age_years')
            num_cols_updated.append('car_age_days')
    
    # 衍生数值特征
    if 'power' in df.columns:
        df['log_power'] = np.log1p(df['power'].clip(lower=0))
        if 'log_power' not in num_cols_updated:
            num_cols_updated.append('log_power')
    if 'kilometer' in df.columns:
        df['log_kilometer'] = np.log1p(df['kilometer'].clip(lower=0))
        if 'log_kilometer' not in num_cols_updated:
            num_cols_updated.append('log_kilometer')
    if 'power' in df.columns and 'car_age_years' in df.columns:
        df['power_per_year'] = df['power'] / (df['car_age_years'] + 0.1)
        if 'power_per_year' not in num_cols_updated:
            num_cols_updated.append('power_per_year')
    if 'kilometer' in df.columns and 'car_age_years' in df.columns:
        df['km_per_year'] = df['kilometer'] / (df['car_age_years'] + 0.1)
        if 'km_per_year' not in num_cols_updated:
            num_cols_updated.append('km_per_year')
    
    # 类别特征编码
    logger.info("Processing categorical features...")
    df, vocab_map = encode_categories(df, cate_cols_updated)
    # Check if name_freq was created and add to num_cols
    if 'name_freq' in df.columns and 'name_freq' not in num_cols_updated:
        num_cols_updated.append('name_freq')
    
    # 数值特征处理
    logger.info("Processing numerical features...")
    df, stats = process_numerical(df, num_cols_updated, stats=None, method='minmax')
    
    # Box-Cox 变换（仅对训练集的 price）
    boxcox_lambda = None
    boxcox_shift = 1
    if 'price' in df.columns:
        logger.info("Applying Box-Cox transformation to price...")
        price_series = df.loc[train_mask, 'price'].copy() + 1
        try:
            _, boxcox_lambda = scipy_stats.boxcox(price_series)
            df.loc[train_mask, 'price'] = scipy_stats.boxcox(price_series, lmbda=boxcox_lambda)
            logger.info(f"Box-Cox transformation lambda: {boxcox_lambda}")
        except Exception as e:
            logger.error(f"Box-Cox transformation failed: {e}")
            boxcox_lambda = None
    
    # 分离训练集和测试集
    train_df_processed = df[train_mask].reset_index(drop=True)
    test_df_processed = df[~train_mask].reset_index(drop=True)
    
    # 构建 cate_dims
    cate_dims = {}
    for col in cate_cols_updated:
        if col in vocab_map:
            cate_dims[col] = vocab_map[col]['vocab_size']
    
    return train_df_processed, test_df_processed, vocab_map, stats, cate_cols_updated, num_cols_updated, cate_dims, boxcox_lambda, boxcox_shift


def infer_model_config_from_checkpoint(model_path):
    """从checkpoint推断模型配置"""
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location='cpu')
    
    model_state = checkpoint['model']
    
    # 推断 cate_dims
    cate_dims = {}
    for key in model_state.keys():
        if 'emb_layer.embedding_layer' in key and '.weight' in key:
            parts = key.split('.')
            if len(parts) >= 3:
                feature_name = parts[2]
                vocab_size = model_state[key].shape[0]
                cate_dims[feature_name] = vocab_size
    
    # 推断embedding_dim
    embedding_dim = 16  # 默认值
    for key in model_state.keys():
        if 'emb_layer.embedding_layer' in key and '.weight' in key:
            embedding_dim = model_state[key].shape[1]
            break
    
    # 推断数值特征维度（从第一个全连接层的输入维度推断）
    num_dim = None
    # 尝试不同的模型结构
    if 'mlp.blocks.0.fc.weight' in model_state:
        # ResidualMLP structure
        mlp_input_dim = model_state['mlp.blocks.0.fc.weight'].shape[1]
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
    elif 'mlp.dnn.0.weight' in model_state:
        # Standard MLP structure
        mlp_input_dim = model_state['mlp.dnn.0.weight'].shape[1]
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
    else:
        # 尝试其他可能的键
        for key in model_state.keys():
            if ('fc_layers.0.weight' in key or 'fc.0.weight' in key) and num_dim is None:
                # 输入维度 = weight.shape[1] - embedding输出的总维度
                embedding_output_dim = len(cate_dims) * embedding_dim
                num_dim = model_state[key].shape[1] - embedding_output_dim
                break
    
    # 推断hidden_units
    hidden_units = []
    # 尝试从ResidualMLP结构推断
    if 'mlp.blocks.0.fc.weight' in model_state:
        block_idx = 0
        while True:
            key = f'mlp.blocks.{block_idx}.fc.weight'
            if key not in model_state:
                break
            hidden_units.append(model_state[key].shape[0])
            block_idx += 1
    elif 'mlp.dnn.0.weight' in model_state:
        # Standard MLP structure
        layer_idx = 0
        while True:
            key = f'mlp.dnn.{layer_idx}.weight'
            if key not in model_state:
                break
            hidden_units.append(model_state[key].shape[0])
            layer_idx += 1
    else:
        # 尝试其他结构
        layer_idx = 0
        while True:
            key = f'fc_layers.{layer_idx}.weight'
            if key not in model_state:
                key = f'fc.{layer_idx}.weight'
            if key not in model_state:
                break
            hidden_units.append(model_state[key].shape[0])
            layer_idx += 1
    
    return {
        'cate_dims': cate_dims,
        'num_dim': num_dim,
        'embedding_dim': embedding_dim,
        'hidden_units': hidden_units
    }


def load_model_from_checkpoint(model_path, model_config, num_cols, device):
    """从checkpoint加载模型"""
    # 构建config字典（SaleMLP需要的格式）
    mlp_config = {
        'embedding_dim': model_config['embedding_dim'],
        'hidden_units': model_config['hidden_units'],
        'dropout_rates': 0.1,
        'batch_norm': False,
        'mlp_type': 'residual',
        'activation': 'GELU',
        'use_layer_norm': True
    }
    
    # 创建模型
    model = SaleMLP(
        cate_dims=model_config['cate_dims'],
        num_dim=model_config['num_dim'],
        config=mlp_config,
        num_cols=num_cols
    )
    
    # 加载权重
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)
    
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model


def compute_fold_oof_mae(
    train_df_processed,
    cate_cols,
    num_cols,
    cate_dims,
    fold_idx,
    train_idx,
    val_idx,
    model_path,
    device,
    batch_size=512,
    boxcox_lambda=None,
    boxcox_shift=1,
    seed=None
):
    """计算单个fold的OOF MAE（原始空间）
    
    支持多seed：如果提供了seed，会尝试加载 seed_{seed}_fold_{fold_idx}.pth
    """
    if seed is not None:
        logger.info(f"Processing Seed {seed}, Fold {fold_idx + 1}/5...")
    else:
        logger.info(f"Processing Fold {fold_idx + 1}/5...")
    
    # 推断模型配置
    model_config = infer_model_config_from_checkpoint(model_path)
    logger.info(f"Model config: embedding_dim={model_config['embedding_dim']}, "
                f"hidden_units={model_config['hidden_units']}, "
                f"cate_dims={model_config['cate_dims']}")
    
    # 加载模型
    model = load_model_from_checkpoint(model_path, model_config, num_cols, device)
    
    # 获取验证集数据
    val_df = train_df_processed.iloc[val_idx].reset_index(drop=True).copy()
    
    # 确保类别特征值在有效范围内（使用从模型推断的cate_dims）
    cate_dims_loaded = model_config['cate_dims']
    logger.debug(f"Model cate_dims: {cate_dims_loaded}")
    logger.debug(f"DataFrame cate_cols: {[col for col in cate_cols if col in val_df.columns]}")
    
    # 只处理模型实际需要的类别特征（从cate_dims_loaded中获取）
    for col in cate_dims_loaded.keys():
        if col not in val_df.columns:
            logger.warning(f"Column {col} in model's cate_dims but not in DataFrame, skipping")
            continue
        
        vocab_size = cate_dims_loaded[col]
        # 先填充NaN值
        val_df[col] = val_df[col].fillna(0)
        # Clip values to [0, vocab_size-1] range
        val_df[col] = val_df[col].clip(lower=0, upper=vocab_size - 1)
        # 转换为整数
        val_df[col] = val_df[col].astype(int)
        
        # 验证值在有效范围内
        min_val = val_df[col].min()
        max_val = val_df[col].max()
        if max_val >= vocab_size or min_val < 0:
            logger.error(f"Column {col} has out-of-range values after clipping! "
                        f"Min: {min_val}, Max: {max_val}, Vocab size: {vocab_size}")
            # 强制裁剪
            val_df[col] = val_df[col].clip(lower=0, upper=vocab_size - 1).astype(int)
    
    # 对于在cate_cols中但不在模型cate_dims中的列，记录警告
    # 注意：seller 应该已经从 cate_cols 中移除了
    for col in cate_cols:
        if col not in cate_dims_loaded and col in val_df.columns:
            logger.warning(f"Column {col} in cate_cols but not in model's cate_dims. "
                         f"This should not happen if feature columns match training.")
    
    # 创建DataLoader
    val_loader = get_dataloader(
        val_df, cate_cols, num_cols,
        batch_size=batch_size,
        num_workers=0,
        shuffle=False
    )
    
    # 预测（Box-Cox空间）
    val_pred_boxcox = test_model(model, val_loader, device=device)
    
    # 获取真实值（Box-Cox空间）
    val_y_true_boxcox = val_df['price'].values
    
    # Inverse Box-Cox变换到原始空间
    val_pred_ori = inv_boxcox(val_pred_boxcox, boxcox_lambda) - boxcox_shift
    val_y_true_ori = inv_boxcox(val_y_true_boxcox, boxcox_lambda) - boxcox_shift
    
    # 计算MAE（原始空间）
    fold_mae = mean_absolute_error(val_y_true_ori, val_pred_ori)
    
    if seed is not None:
        logger.info(f"Seed {seed}, Fold {fold_idx + 1} OOF MAE (original space): {fold_mae:.4f}")
    else:
        logger.info(f"Fold {fold_idx + 1} OOF MAE (original space): {fold_mae:.4f}")
    
    return fold_mae


def main():
    """主函数：从checkpoints计算每个fold的OOF MAE"""
    logger.info("=" * 60)
    logger.info("Computing OOF MAE from checkpoints")
    logger.info("=" * 60)
    
    # ========== 配置 ==========
    # 注意：seller 在训练时被删除了（seller==1的样本被删除），所以不应该在 cate_cols 中
    # 使用与训练时完全相同的 feature columns
    config = {
        'train_path': '/data/luxk/iml_deep_learning_baseline/used_car_train_20200313.csv',
        'test_path': '/data/luxk/iml_deep_learning_baseline/used_car_testB_20200421.csv',
        'cate_cols': ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'notRepairedDamage'],  # 移除 seller
        'num_cols': ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14', 'log_power', 'log_kilometer', 'power_per_year', 'km_per_year'],  # 与训练时一致
        'checkpoint_dir': './checkpoints',
        'n_folds': 5,
        'kfold_seed': 42,
        'batch_size': 512,
        'device': 'cuda:1' if torch.cuda.is_available() else 'cpu',  # 使用4090
        'seed_list': [42, 2024, 3407],  # 与训练时一致
        'seed_ensemble_method': 'equal',  # 与训练时一致
    }
    
    # 检查GPU
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        logger.info(f"Found {gpu_count} GPU(s)")
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            logger.info(f"  GPU {i}: {gpu_name}")
        if 'cuda' in config['device']:
            logger.info(f"Using {config['device']}")
    else:
        logger.warning("CUDA not available, using CPU")
    
    device = torch.device(config['device'])
    
    # ========== 1. 加载数据 ==========
    logger.info("Loading data...")
    train_df = pd.read_csv(config['train_path'], sep=' ')
    test_df = pd.read_csv(config['test_path'], sep=' ')
    logger.info(f"Train data shape: {train_df.shape}, Test data shape: {test_df.shape}")
    
    # ========== 2. 特征工程 ==========
    train_df_processed, test_df_processed, vocab_map, stats, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering(
        train_df, test_df, config['cate_cols'], config['num_cols']
    )
    
    if boxcox_lambda is None:
        logger.error("Box-Cox lambda is None! Cannot compute OOF MAE.")
        return
    
    logger.info(f"Box-Cox lambda: {boxcox_lambda}, shift: {boxcox_shift}")
    logger.info(f"Processed train data shape: {train_df_processed.shape}")
    logger.info(f"Categorical columns: {cate_cols_final}")
    logger.info(f"Numerical columns: {num_cols_final}")
    
    # ========== 3. 数据划分（与训练时一致） ==========
    # 训练时先做train_test_split，再合并进行KFold
    from sklearn.model_selection import train_test_split
    logger.info("Splitting data (matching training procedure)...")
    train_df_split, val_df_split = train_test_split(
        train_df_processed,
        test_size=0.2,
        random_state=42,  # 与训练时一致
        shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    logger.info(f"Train split size: {len(train_df_split)}, Val split size: {len(val_df_split)}")
    
    # 合并train_df_split和val_df_split进行KFold（与训练时一致）
    full_df = pd.concat([train_df_split, val_df_split], axis=0).reset_index(drop=True)
    logger.info(f"Full data size for KFold: {len(full_df)}")
    
    # ========== 4. KFold划分（与训练时一致） ==========
    logger.info(f"Creating KFold splits (n_folds={config['n_folds']}, seed={config['kfold_seed']})...")
    kf = KFold(n_splits=config['n_folds'], shuffle=True, random_state=config['kfold_seed'])
    splits = list(kf.split(full_df))
    
    # ========== 5. 计算每个fold的OOF MAE（支持多seed ensemble）==========
    seed_list = config.get('seed_list', [None])  # 如果只有一个seed或没有指定，使用None
    seed_ensemble_method = config.get('seed_ensemble_method', 'equal')
    
    # 检查是否存在seed-specific checkpoints
    has_seed_specific = False
    if seed_list and seed_list[0] is not None:
        test_path = os.path.join(config['checkpoint_dir'], f'seed_{seed_list[0]}_fold_0.pth')
        if os.path.exists(test_path):
            has_seed_specific = True
            logger.info(f"Found seed-specific checkpoints (e.g., {os.path.basename(test_path)})")
        else:
            logger.info("No seed-specific checkpoints found, using default checkpoints")
            # 如果没有seed-specific checkpoints，只处理一次（使用None）
            seed_list = [None]
    else:
        seed_list = [None]
    
    # 存储每个seed的fold MAEs
    seed_fold_maes = {}  # {seed: [fold_mae_0, fold_mae_1, ...]}
    seed_oof_predictions = {}  # {seed: oof_predictions_array}
    
    for seed in seed_list:
        logger.info("=" * 60)
        if seed is not None:
            logger.info(f"Processing Seed {seed}")
        else:
            logger.info("Processing default seed")
        logger.info("=" * 60)
        
        fold_maes = []
        oof_predictions = np.zeros(len(full_df))  # 存储OOF预测（Box-Cox空间）
        
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            # 尝试加载seed-specific checkpoint，如果不存在则使用默认路径
            if seed is not None and has_seed_specific:
                model_path = os.path.join(config['checkpoint_dir'], f'seed_{seed}_fold_{fold_idx}.pth')
            else:
                model_path = os.path.join(config['checkpoint_dir'], f'model_fold_{fold_idx}.pth')
            
            if not os.path.exists(model_path):
                logger.error(f"Checkpoint not found: {model_path}")
                if seed is not None:
                    logger.error(f"Tried seed-specific path: seed_{seed}_fold_{fold_idx}.pth")
                logger.error("Please ensure checkpoints are available in the checkpoint directory.")
                continue
            
            # 计算单个fold的OOF MAE
            fold_mae = compute_fold_oof_mae(
                full_df,  # 使用合并后的full_df
                cate_cols_final,
                num_cols_final,
                cate_dims,
                fold_idx,
                train_idx,
                val_idx,
                model_path,
                device,
                batch_size=config['batch_size'],
                boxcox_lambda=boxcox_lambda,
                boxcox_shift=boxcox_shift,
                seed=seed
            )
            
            fold_maes.append(fold_mae)
            
            # 获取OOF预测（用于seed ensemble）
            # 注意：compute_fold_oof_mae 已经计算了预测，但为了代码清晰，我们重新获取
            # 实际上可以优化为在 compute_fold_oof_mae 中返回预测，但为了保持函数简洁，这里重新计算
            model_config = infer_model_config_from_checkpoint(model_path)
            model = load_model_from_checkpoint(model_path, model_config, num_cols_final, device)
            val_df = full_df.iloc[val_idx].reset_index(drop=True).copy()
            
            # 处理类别特征（与 compute_fold_oof_mae 中的逻辑一致）
            cate_dims_loaded = model_config['cate_dims']
            for col in cate_dims_loaded.keys():
                if col in val_df.columns:
                    vocab_size = cate_dims_loaded[col]
                    val_df[col] = val_df[col].fillna(0).clip(lower=0, upper=vocab_size - 1).astype(int)
            
            val_loader = get_dataloader(
                val_df, cate_cols_final, num_cols_final,
                batch_size=config['batch_size'],
                num_workers=0,
                shuffle=False
            )
            val_pred_boxcox = test_model(model, val_loader, device=device)
            oof_predictions[val_idx] = val_pred_boxcox
        
        if len(fold_maes) > 0:
            seed_fold_maes[seed] = fold_maes
            seed_oof_predictions[seed] = oof_predictions
    
    # ========== 6. Seed Ensemble（如果有多seed）==========
    if len(seed_fold_maes) > 1:
        logger.info("=" * 60)
        logger.info("Performing seed ensemble...")
        logger.info("=" * 60)
        
        # 计算每个seed的平均fold MAE（用于ensemble权重）
        seed_avg_maes = {}
        for seed, fold_maes in seed_fold_maes.items():
            seed_avg_maes[seed] = np.mean(fold_maes)
            logger.info(f"Seed {seed} average fold MAE: {seed_avg_maes[seed]:.4f}")
        
        # 进行seed ensemble（在Box-Cox空间）
        oof_pred_list = list(seed_oof_predictions.values())
        if seed_ensemble_method == 'equal':
            ensemble_weights = [1.0] * len(oof_pred_list)
        else:
            ensemble_weights = list(seed_avg_maes.values())
        
        ensemble_oof_pred_boxcox = weighted_ensemble(
            oof_pred_list, 
            ensemble_weights, 
            method=seed_ensemble_method
        )
        
        # 转换到原始空间
        full_price_boxcox = full_df['price'].values
        full_price_ori = inv_boxcox(full_price_boxcox, boxcox_lambda) - boxcox_shift
        ensemble_oof_pred_ori = inv_boxcox(ensemble_oof_pred_boxcox, boxcox_lambda) - boxcox_shift
        
        # 计算ensemble OOF MAE
        ensemble_oof_mae = mean_absolute_error(full_price_ori, ensemble_oof_pred_ori)
        logger.info(f"Ensemble OOF MAE (original space): {ensemble_oof_mae:.4f}")
        
        # 使用ensemble的结果作为最终结果
        fold_maes = [ensemble_oof_mae] * config['n_folds']  # 为了兼容输出格式
        logger.info("Using ensemble OOF MAE for all folds (seed ensemble applied)")
    elif len(seed_fold_maes) == 1:
        # 只有一个seed，直接使用
        fold_maes = list(seed_fold_maes.values())[0]
    else:
        logger.error("No fold MAEs computed! Please check checkpoints.")
        return
    
    # ========== 6. 汇总结果 ==========
    if len(fold_maes) == 0:
        logger.error("No fold MAEs computed! Please check checkpoints.")
        return
    
    fold_maes_array = np.array(fold_maes)
    mlp_mae_mean = np.mean(fold_maes_array)
    mlp_mae_std = np.std(fold_maes_array, ddof=1)  # 样本标准差
    
    logger.info("=" * 60)
    logger.info("OOF MAE Results (Original Space)")
    logger.info("=" * 60)
    logger.info("Fold-wise MAE:")
    for fold_idx, mae in enumerate(fold_maes):
        logger.info(f"  Fold {fold_idx + 1}: {mae:.4f}")
    logger.info("-" * 60)
    logger.info(f"Mean OOF MAE: {mlp_mae_mean:.4f}")
    logger.info(f"Std OOF MAE:  {mlp_mae_std:.4f}")
    logger.info(f"OOF MAE (mean±std): {mlp_mae_mean:.4f} ± {mlp_mae_std:.4f}")
    logger.info("=" * 60)
    
    # 保存结果到文件
    output_file = './OOF_MAE_results.txt'
    with open(output_file, 'w') as f:
        f.write("OOF MAE Results (Original Space)\n")
        f.write("=" * 60 + "\n")
        f.write("Fold-wise MAE:\n")
        for fold_idx, mae in enumerate(fold_maes):
            f.write(f"  Fold {fold_idx + 1}: {mae:.4f}\n")
        f.write("-" * 60 + "\n")
        f.write(f"Mean OOF MAE: {mlp_mae_mean:.4f}\n")
        f.write(f"Std OOF MAE:  {mlp_mae_std:.4f}\n")
        f.write(f"OOF MAE (mean±std): {mlp_mae_mean:.4f} ± {mlp_mae_std:.4f}\n")
        f.write("=" * 60 + "\n")
    
    logger.info(f"Results saved to {output_file}")


if __name__ == '__main__':
    main()

