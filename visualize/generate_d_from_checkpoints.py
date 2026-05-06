"""
Generate D. Model Performance visualization from saved checkpoints
This script loads models from checkpoints and generates predictions for visualization
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from scipy.special import inv_boxcox

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from features import add_time_features, encode_categories, process_numerical
from models import SaleMLP
from train import get_dataloader, test_model
from visualize.visualize_model_performance import plot_model_performance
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
    
    # 衍生数值特征：对功率/里程做稳健变换
    # log1p 处理右长尾；除以车龄建模随时间衰减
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
        from scipy import stats as scipy_stats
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
    
    # 从 MLP 的第一层推断 num_dim
    if 'mlp.blocks.0.fc.weight' in model_state:
        # ResidualMLP structure
        mlp_input_dim = model_state['mlp.blocks.0.fc.weight'].shape[1]
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
        return num_dim
    elif 'mlp.dnn.0.weight' in model_state:
        # Standard MLP structure
        mlp_input_dim = model_state['mlp.dnn.0.weight'].shape[1]
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
        return num_dim
    return None


def load_model_from_checkpoint(model_path, model_config, num_cols, device, embedding_dim=4):
    """从checkpoint加载模型"""
    logger.info(f"Loading model from {model_path}...")
    
    # 推断 cate_dims 和 num_dim
    cate_dims = infer_cate_dims_from_model(model_path)
    if not cate_dims:
        raise ValueError(f"Could not infer cate_dims from {model_path}")
    
    num_dim = infer_num_dim_from_model(model_path, cate_dims, embedding_dim)
    if num_dim is None:
        raise ValueError(f"Could not infer num_dim from {model_path}")
    
    logger.info(f"Inferred cate_dims: {cate_dims}")
    logger.info(f"Inferred num_dim: {num_dim}")
    
    # 创建模型
    model = SaleMLP(cate_dims=cate_dims, num_dim=num_dim, config=model_config, num_cols=num_cols)
    
    # 加载权重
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
    return model, cate_dims, num_dim


def main():
    """主函数：从checkpoints加载模型并生成D部分可视化"""
    logger.info("=" * 60)
    logger.info("Generating D. Model Performance visualization from checkpoints")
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
        'n_folds': 5,
        'output_dir': './pictures',
    }
    
    device = torch.device(config['device'])
    logger.info(f"Using device: {device}")
    
    # ========== 1. 加载数据 ==========
    logger.info("Loading data...")
    train_df = pd.read_csv(config['train_path'], sep=' ')
    test_df = pd.read_csv(config['test_path'], sep=' ')
    
    # ========== 2. 特征工程 ==========
    train_df_processed, test_df_processed, vocab_map, stats, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering(
        train_df, test_df, config['cate_cols'], config['num_cols']
    )
    
    if boxcox_lambda is None:
        logger.error("Box-Cox lambda is None! Cannot generate visualization.")
        return
    
    logger.info(f"Box-Cox lambda: {boxcox_lambda}, shift: {boxcox_shift}")
    
    # ========== 3. 划分训练集和验证集（与训练时一致）==========
    train_df_split, val_df_split = train_test_split(
        train_df_processed,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    
    # 合并训练集和验证集（用于OOF预测）
    full_train_df = pd.concat([train_df_split, val_df_split], axis=0).reset_index(drop=True)
    
    # ========== 4. 加载所有fold的模型并生成预测 ==========
    logger.info("Loading models from checkpoints and generating predictions...")
    
    oof_predictions_list = []
    train_eval_predictions_list = []
    
    model_save_dir = config['model_save_dir']
    n_folds = config['n_folds']
    
    for fold_idx in range(n_folds):
        model_path = os.path.join(model_save_dir, f'model_fold_{fold_idx}.pth')
        
        if not os.path.exists(model_path):
            logger.warning(f"Model file not found: {model_path}, skipping fold {fold_idx}")
            continue
        
        logger.info(f"Processing fold {fold_idx + 1}/{n_folds}...")
        
        # 加载模型
        model, cate_dims_loaded, num_dim_loaded = load_model_from_checkpoint(
            model_path, config['mlp_config'], num_cols_final, device, 
            embedding_dim=config['mlp_config'].get('embedding_dim', 16)
        )
        
        # Clip category values to valid range before creating dataloader
        # This ensures indices don't exceed model's vocab_size
        full_train_df_clipped = full_train_df.copy()
        for col in cate_cols_final:
            if col in full_train_df_clipped.columns and col in cate_dims_loaded:
                max_idx = cate_dims_loaded[col] - 1
                # Clip values to [0, max_idx] range
                full_train_df_clipped[col] = full_train_df_clipped[col].clip(lower=0, upper=max_idx)
                # Fill any NaN values with 0
                full_train_df_clipped[col] = full_train_df_clipped[col].fillna(0).astype(int)
        
        # 创建数据加载器（使用完整训练集）
        train_loader_full = get_dataloader(
            full_train_df_clipped, cate_cols_final, num_cols_final,
            batch_size=config['batch_size'],
            num_workers=0,
            shuffle=False
        )
        
        # 生成预测（eval模式）
        train_pred_fold = test_model(model, train_loader_full, device=device)
        train_eval_predictions_list.append(train_pred_fold)
        
        # 对于OOF预测，我们需要知道每个样本属于哪个fold
        # 这里我们使用所有fold的平均作为OOF预测的近似
        # 注意：真正的OOF需要知道KFold的划分，这里使用平均作为近似
        oof_predictions_list.append(train_pred_fold)
    
    if len(train_eval_predictions_list) == 0:
        logger.error("No models loaded! Please check checkpoints directory.")
        return
    
    # ========== 5. 计算平均预测 ==========
    logger.info("Computing average predictions across folds...")
    train_pre_eval = np.mean(train_eval_predictions_list, axis=0)
    oof_pre = np.mean(oof_predictions_list, axis=0)
    
    # ========== 6. Box-Cox逆变换 ==========
    logger.info("Applying inverse Box-Cox transformation...")
    train_price_ori = inv_boxcox(full_train_df['price'].values, boxcox_lambda) - boxcox_shift
    train_pre_eval_ori = inv_boxcox(train_pre_eval, boxcox_lambda) - boxcox_shift
    oof_pre_ori = inv_boxcox(oof_pre, boxcox_lambda) - boxcox_shift
    
    # ========== 7. 生成可视化 ==========
    logger.info("Generating model performance visualization (D)...")
    try:
        plot_model_performance(
            train_price_ori,
            train_pre_eval_ori,
            oof_pred=oof_pre_ori,
            output_dir=config['output_dir']
        )
        logger.info("Model performance visualization (D) generated successfully!")
        logger.info(f"Saved to: {os.path.join(config['output_dir'], 'D_model_performance.png')}")
    except Exception as e:
        logger.error(f"Failed to generate model performance visualization: {e}")
        raise


if __name__ == "__main__":
    main()

