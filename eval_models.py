"""
评估已保存的模型并计算 MAE
加载 checkpoints 中的模型，对训练集和验证集进行预测，计算 2 个 MAE
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from scipy.special import inv_boxcox

# 使用自定义的 logger 模块
from utils.logger import logger

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from features import add_time_features, encode_categories, process_numerical
from models import SaleMLP
from train import get_dataloader, test_model
from config import NUM_COLS, CATE_COLS, MLP_CONFIG, TRAIN_CONFIG


def load_data(train_path, test_path):
    """加载数据"""
    logger.info(f"Loading data from {train_path} and {test_path}...")
    # 数据文件使用空格分隔
    train_df = pd.read_csv(train_path, sep=' ')
    test_df = pd.read_csv(test_path, sep=' ')
    logger.info(f"Train size: {len(train_df)}, Test size: {len(test_df)}")
    return train_df, test_df


def preprocess_data(df, train_mask=None):
    """数据预处理（与训练时一致）"""
    logger.info("Preprocessing data...")
    
    # 删除 SaleID 列
    if 'SaleID' in df.columns:
        df = df.drop(columns=['SaleID'])
    
    # 注意：不删除 name 列，它会在 encode_categories 中被处理（创建 name_freq）
    
    # 异常点处理：删除训练集特有的数据（seller==1）
    # 注意：只删除训练集中 seller==1 的行，保留测试集中的 seller==1
    if train_mask is not None and 'seller' in df.columns:
        df = df[~((train_mask) & (df['seller'] == 1))].reset_index(drop=True)
    
    # 异常值处理：power clip
    if 'power' in df.columns:
        df.loc[df['power'] > 600, 'power'] = 600
    
    # notRepairedDamage 转换为数值（如果存在）
    if 'notRepairedDamage' in df.columns:
        df['notRepairedDamage'] = df['notRepairedDamage'].replace('-', '0.0')
        df['notRepairedDamage'] = pd.to_numeric(df['notRepairedDamage'], errors='coerce')
    
    return df


def feature_engineering(train_df, test_df, cate_cols, num_cols):
    """特征工程（与训练时一致）"""
    logger.info("Starting feature engineering...")
    
    # 合并数据用于特征工程
    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    train_mask = df['price'].notna()
    
    # 数据预处理（可能会删除一些行，比如 seller==1）
    df = preprocess_data(df, train_mask)
    
    # 重新创建 train_mask，因为 preprocess_data 可能删除了某些行
    train_mask = df['price'].notna()
    
    # 更新列列表（可能删除了某些列）
    cate_cols_updated = [col for col in cate_cols if col in df.columns]
    num_cols_updated = [col for col in num_cols if col in df.columns]
    
    # 时间特征处理
    if 'regDate' in df.columns and 'creatDate' in df.columns:
        logger.info("Adding time features...")
        df = add_time_features(df)
        if 'car_age_years' in df.columns and 'car_age_years' not in num_cols_updated:
            num_cols_updated.append('car_age_years')
            num_cols_updated.append('car_age_days')

    # 衍生数值特征：log/按车龄缩放，降低长尾并建模衰减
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
    
    # 类别特征处理（在合并数据上处理，确保所有类别值都被编码）
    logger.info("Processing categorical features...")
    df, vocab_map = encode_categories(df, cate_cols_updated)
    
    # 如果创建了 name_freq，添加到 num_cols（与训练时一致）
    if 'name_freq' in df.columns and 'name_freq' not in num_cols_updated:
        num_cols_updated.append('name_freq')
        logger.info("Added 'name_freq' to num_cols_updated")
    elif 'name_freq' not in df.columns:
        logger.warning("'name_freq' not found in df.columns after categorical encoding!")
    
    logger.info(f"num_cols_updated after all processing: {num_cols_updated} (count: {len(num_cols_updated)})")
    
    # 数值特征处理（notebook Cell 13：在合并数据上进行归一化）
    # 注意：notebook 是在整个数据集上计算 min/max，而不是只在训练集上
    logger.info("Processing numerical features...")
    df, stats = process_numerical(
        df, num_cols_updated, stats=None, method='minmax'
    )
    
    # 分离训练集和测试集（notebook Cell 14）
    # 使用布尔索引分离数据（train_mask 已经与 df 的长度匹配）
    train_df_processed = df[train_mask].reset_index(drop=True)
    test_df_processed = df[~train_mask].reset_index(drop=True)
    
    # 删除测试集的 price 列（notebook Cell 14: del test_df['price']）
    if 'price' in test_df_processed.columns:
        test_df_processed = test_df_processed.drop(columns=['price'])
    
    # Box-Cox 变换（仅对训练集的 price）
    boxcox_lambda = None
    boxcox_shift = 0
    if 'price' in train_df_processed.columns:
        logger.info("Applying Box-Cox transformation to price...")
        from scipy import stats as scipy_stats
        
        price_series = train_df_processed['price'].copy()
        
        # 清理数据
        if price_series.isnull().any():
            median_price = price_series.median()
            price_series = price_series.fillna(median_price)
        
        if np.isinf(price_series).any():
            max_finite_price = price_series[np.isfinite(price_series)].max()
            price_series[np.isinf(price_series)] = max_finite_price
        
        if (price_series <= 0).any():
            min_positive_price = price_series[price_series > 0].min()
            if not pd.isna(min_positive_price):
                price_series = price_series + (min_positive_price / 2)
                boxcox_shift = min_positive_price / 2
        
        try:
            fitted_data, fitted_lambda = scipy_stats.boxcox(price_series)
            train_df_processed['price'] = fitted_data
            boxcox_lambda = fitted_lambda
            logger.info(f"Box-Cox transformation lambda: {fitted_lambda}, shift: {boxcox_shift}")
        except Exception as e:
            logger.error(f"Box-Cox transformation failed: {e}")
            boxcox_lambda, boxcox_shift = 0, 0
    
    # 构建 cate_dims（用于模型）- 与训练时一致：从 vocab_map 中获取
    cate_dims = {}
    for col in cate_cols_updated:
        if col in vocab_map:
            cate_dims[col] = vocab_map[col]['vocab_size']
    
    # 确定最终的特征列
    cate_cols_final = [col for col in cate_cols_updated if col in train_df_processed.columns]
    num_cols_final = [col for col in num_cols_updated if col in train_df_processed.columns]
    
    logger.info(f"Final cate_cols: {cate_cols_final}")
    logger.info(f"Final num_cols: {num_cols_final}")
    logger.info(f"cate_dims: {cate_dims}")
    
    return train_df_processed, test_df_processed, vocab_map, stats, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift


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
            # 提取特征名称，例如：emb_layer.embedding_layer.model.weight -> model
            parts = key.split('.')
            if len(parts) >= 3:
                feature_name = parts[2]
                # 获取 embedding 的 vocab_size（weight 的第一个维度）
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
    if 'mlp.dnn.0.weight' in model_state:
        mlp_input_dim = model_state['mlp.dnn.0.weight'].shape[1]
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
        return num_dim
    return None


def load_model(model_path, cate_dims, num_dim, model_config, num_cols, device):
    """加载模型"""
    logger.info(f"Loading model from {model_path}...")
    
    # 从模型文件中推断实际的 cate_dims（覆盖传入的参数）
    inferred_cate_dims = infer_cate_dims_from_model(model_path)
    if inferred_cate_dims:
        logger.info(f"从模型文件中推断的 cate_dims: {inferred_cate_dims}")
        cate_dims = inferred_cate_dims
    
    # 从模型文件中推断实际的 num_dim（覆盖传入的参数）
    inferred_num_dim = infer_num_dim_from_model(model_path, cate_dims)
    if inferred_num_dim is not None:
        logger.info(f"从模型文件中推断的 num_dim: {inferred_num_dim}")
        num_dim = inferred_num_dim
    
    model = SaleMLP(cate_dims=cate_dims, num_dim=num_dim, config=model_config, num_cols=num_cols)
    
    # 加载模型权重
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # 旧版本的 PyTorch 不支持 weights_only 参数
        checkpoint = torch.load(model_path, map_location=device)
    
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    return model, cate_dims, num_dim


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始评估已保存的模型")
    logger.info("=" * 60)
    
    # ========== 配置 ==========
    config = {
        'train_path': '/data/luxk/iml_deep_learning_baseline/used_car_train_20200313.csv',
        'test_path': '/data/luxk/iml_deep_learning_baseline/used_car_testB_20200421.csv',
        'cate_cols': CATE_COLS,
        'num_cols': NUM_COLS,
        'mlp_config': MLP_CONFIG,
        'batch_size': TRAIN_CONFIG.get('batch_size', 512),
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'model_save_dir': './checkpoints',
        'n_folds': 5,  # 假设使用 5 折交叉验证
    }
    
    device = torch.device(config['device'])
    logger.info(f"Using device: {device}")
    
    # ========== 1. 加载数据 ==========
    train_df, test_df = load_data(config['train_path'], config['test_path'])
    
    # ========== 2. 数据预处理 ==========
    train_df = preprocess_data(train_df)
    
    # ========== 3. 特征工程 ==========
    train_df_processed, test_df_processed, vocab_map, stats, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering(
        train_df, test_df, config['cate_cols'], config['num_cols']
    )
    
    # ========== 4. 划分训练集和验证集（与训练时一致）==========
    train_df_split, val_df_split = train_test_split(
        train_df_processed,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    logger.info(f"Train size: {len(train_df_split)}, Val size: {len(val_df_split)}")
    
    # ========== 5. 加载所有 fold 的模型 ==========
    model_save_dir = config['model_save_dir']
    n_folds = config['n_folds']
    
    models = []
    # 从第一个模型文件中推断实际的 cate_dims 和 num_dim
    first_model_path = os.path.join(model_save_dir, f'model_fold_0.pth')
    if os.path.exists(first_model_path):
        inferred_cate_dims = infer_cate_dims_from_model(first_model_path)
        inferred_num_dim = infer_num_dim_from_model(first_model_path, inferred_cate_dims)
        if inferred_cate_dims:
            logger.info(f"从模型文件中推断的 cate_dims: {inferred_cate_dims}")
            cate_dims = inferred_cate_dims
        if inferred_num_dim is not None:
            logger.info(f"从模型文件中推断的 num_dim: {inferred_num_dim}")
            num_dim_actual = inferred_num_dim
        else:
            num_dim_actual = len(num_cols_final)
    else:
        num_dim_actual = len(num_cols_final)
    
    # 根据推断的 num_dim 调整 num_cols_final
    # 如果 num_dim_actual 与 num_cols_final 的长度不一致，需要调整
    logger.info(f"num_dim_actual: {num_dim_actual}, num_cols_final length: {len(num_cols_final)}")
    logger.info(f"num_cols_final: {num_cols_final}")
    
    if num_dim_actual != len(num_cols_final):
        logger.warning(f"num_dim ({num_dim_actual}) 与 num_cols_final 的长度 ({len(num_cols_final)}) 不一致")
        if num_dim_actual > len(num_cols_final):
            # 如果模型期望的维度大于实际特征数，可能需要添加缺失的特征
            logger.error(f"模型期望 {num_dim_actual} 个数值特征，但只有 {len(num_cols_final)} 个！")
            logger.error("这可能是因为特征工程流程不一致。")
            # 尝试使用所有可用的特征
            num_cols_final_adjusted = num_cols_final
        else:
            # 使用前 num_dim_actual 个数值特征
            logger.warning(f"将使用前 {num_dim_actual} 个数值特征")
            num_cols_final_adjusted = num_cols_final[:num_dim_actual]
    else:
        num_cols_final_adjusted = num_cols_final
    
    # 根据推断的 cate_dims 调整 cate_cols_final（移除不在 cate_dims 中的列）
    cate_cols_final_adjusted = [col for col in cate_cols_final if col in cate_dims]
    if len(cate_cols_final_adjusted) != len(cate_cols_final):
        removed_cols = set(cate_cols_final) - set(cate_cols_final_adjusted)
        logger.warning(f"从 cate_cols_final 中移除了以下列（不在模型中）: {removed_cols}")
    
    logger.info(f"调整后的 cate_cols: {cate_cols_final_adjusted} (数量: {len(cate_cols_final_adjusted)})")
    logger.info(f"调整后的 num_cols: {num_cols_final_adjusted} (数量: {len(num_cols_final_adjusted)})")
    
    # 验证维度匹配
    embedding_dim = config['mlp_config'].get('embedding_dim', 4)
    expected_input_dim = num_dim_actual + len(cate_cols_final_adjusted) * embedding_dim
    logger.info(f"期望的 MLP 输入维度: {expected_input_dim} = {num_dim_actual} (数值) + {len(cate_cols_final_adjusted)} (类别) × {embedding_dim} (embedding_dim)")
    
    if len(num_cols_final_adjusted) != num_dim_actual:
        logger.error(f"数值特征数量不匹配！期望 {num_dim_actual} 个，实际 {len(num_cols_final_adjusted)} 个")
        logger.error(f"这可能导致模型输入维度不匹配。")
    
    for fold_idx in range(n_folds):
        model_path = os.path.join(model_save_dir, f'model_fold_{fold_idx}.pth')
        if not os.path.exists(model_path):
            logger.warning(f"Model file not found: {model_path}, skipping fold {fold_idx}")
            continue
        
        model, cate_dims_loaded, num_dim_loaded = load_model(
            model_path, 
            cate_dims, 
            num_dim_actual, 
            config['mlp_config'], 
            num_cols_final_adjusted, 
            device
        )
        models.append(model)
        # 更新 cate_dims 和 num_dim（使用第一个模型的值）
        if fold_idx == 0:
            cate_dims = cate_dims_loaded
            num_dim_actual = num_dim_loaded
        logger.info(f"Loaded model for fold {fold_idx}")
    
    if len(models) == 0:
        logger.error("No models found! Please check the model_save_dir.")
        return
    
    logger.info(f"Loaded {len(models)} models")
    
    # ========== 6. 对训练集和验证集进行预测 ==========
    batch_size = config['batch_size']
    
    # 使用调整后的特征列
    cate_cols_to_use = cate_cols_final_adjusted
    num_cols_to_use = num_cols_final_adjusted
    
    # 确保类别特征的编码值在有效范围内（0 到 vocab_size-1）
    logger.info("Clipping categorical feature values to valid range...")
    for col in cate_cols_to_use:
        if col in train_df_split.columns and col in cate_dims:
            max_val = cate_dims[col] - 1
            train_df_split[col] = train_df_split[col].clip(0, max_val)
            val_df_split[col] = val_df_split[col].clip(0, max_val)
            logger.info(f"  {col}: clipped to [0, {max_val}]")
    
    # 创建数据加载器
    train_loader = get_dataloader(
        train_df_split, cate_cols_to_use, num_cols_to_use,
        batch_size=batch_size, num_workers=0, shuffle=False
    )
    val_loader = get_dataloader(
        val_df_split, cate_cols_to_use, num_cols_to_use,
        batch_size=batch_size, num_workers=0, shuffle=False
    )
    
    # 合并训练集和验证集（用于计算完整的训练集 MAE）
    full_train_df = pd.concat([train_df_split, val_df_split], axis=0).reset_index(drop=True)
    # 确保合并后的数据也进行了 clip
    for col in cate_cols_to_use:
        if col in full_train_df.columns and col in cate_dims:
            max_val = cate_dims[col] - 1
            full_train_df[col] = full_train_df[col].clip(0, max_val)
    
    full_train_loader = get_dataloader(
        full_train_df, cate_cols_to_use, num_cols_to_use,
        batch_size=batch_size, num_workers=0, shuffle=False
    )
    
    # 使用所有模型进行预测并取平均
    logger.info("Predicting on training set (full)...")
    train_preds_all = []
    for model in models:
        train_pred = test_model(model, full_train_loader, device=device)
        train_preds_all.append(train_pred)
    train_pred_avg = np.mean(train_preds_all, axis=0)
    
    logger.info("Predicting on validation set...")
    val_preds_all = []
    for model in models:
        val_pred = test_model(model, val_loader, device=device)
        val_preds_all.append(val_pred)
    val_pred_avg = np.mean(val_preds_all, axis=0)
    
    # ========== 7. 计算 MAE（原始空间）==========
    logger.info("=" * 60)
    logger.info("计算 MAE（原始价格空间）")
    logger.info("=" * 60)
    
    # 对预测结果进行逆 Box-Cox 变换
    if boxcox_lambda is not None and boxcox_lambda != 0:
        train_pred_ori = inv_boxcox(train_pred_avg, boxcox_lambda) - boxcox_shift
        val_pred_ori = inv_boxcox(val_pred_avg, boxcox_lambda) - boxcox_shift
        
        # 对真实标签进行逆 Box-Cox 变换
        train_price_ori = inv_boxcox(full_train_df['price'], boxcox_lambda) - boxcox_shift
        val_price_ori = inv_boxcox(val_df_split['price'], boxcox_lambda) - boxcox_shift
    else:
        train_pred_ori = train_pred_avg
        val_pred_ori = val_pred_avg
        train_price_ori = full_train_df['price']
        val_price_ori = val_df_split['price']
    
    # 计算 MAE
    train_mae = mean_absolute_error(train_price_ori, train_pred_ori)
    val_mae = mean_absolute_error(val_price_ori, val_pred_ori)
    
    # ========== 8. 输出结果 ==========
    logger.info("")
    logger.info("=" * 60)
    logger.info("最终 MAE 对比（用于公平比较）：")
    logger.info(f"  训练集 MAE (eval mode): {train_mae:.2f}")
    logger.info(f"  验证集 MAE (KFold average): {val_mae:.2f}")
    logger.info("=" * 60)
    logger.info("")
    
    # 也输出 Box-Cox 空间的 MAE（用于参考）
    train_mae_boxcox = mean_absolute_error(full_train_df['price'], train_pred_avg)
    val_mae_boxcox = mean_absolute_error(val_df_split['price'], val_pred_avg)
    logger.info("Box-Cox 空间的 MAE（参考）：")
    logger.info(f"  训练集 MAE (Box-Cox space): {train_mae_boxcox:.6f}")
    logger.info(f"  验证集 MAE (Box-Cox space): {val_mae_boxcox:.6f}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
