"""
主训练入口文件
整合所有步骤：数据加载、特征工程、模型训练、集成、保存结果
"""

import os
import sys

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import torch

# 使用自定义的 logger 模块，避免 loguru 导入卡住
from utils.logger import logger

# 添加当前目录到路径，确保可以导入模块
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from features import add_time_features, encode_categories, process_numerical
from models import SaleMLP
from train import train_mlp, get_dataloader, test_model
from ensemble import weighted_ensemble


def load_data(train_path, test_path):
    """
    加载训练和测试数据
    
    Parameters:
    -----------
    train_path : str
        训练数据路径
    test_path : str
        测试数据路径
    
    Returns:
    --------
    train_df : pd.DataFrame
        训练数据
    test_df : pd.DataFrame
        测试数据
    """
    logger.info("Loading data...")
    train_df = pd.read_csv(train_path, sep=' ')
    test_df = pd.read_csv(test_path, sep=' ')
    logger.info(f"Train data shape: {train_df.shape}, Test data shape: {test_df.shape}")
    return train_df, test_df


def preprocess_data(df, train_mask):
    """
    数据预处理（删除无关列、异常值处理等）
    
    Parameters:
    -----------
    df : pd.DataFrame
        数据框
    train_mask : pd.Series
        训练集mask（用于识别训练集数据）
    
    Returns:
    --------
    df : pd.DataFrame
        处理后的数据框
    """
    df = df.copy()
    
    # 1. 处理 name 特征：计算 name_freq
    if 'name' in df.columns:
        name_counts = df['name'].value_counts().to_dict()
        df['name_freq'] = df['name'].map(name_counts)
        df = df.drop(columns=['name'])
    
    # 删除 SaleID 列
    if 'SaleID' in df.columns:
        df = df.drop(columns=['SaleID'])
    
    # 2. 异常点处理：删除训练集特有的数据（seller==1）
    df = df[~((train_mask) & (df['seller'] == 1))].reset_index(drop=True)
    
    # 3. 异常值处理：power clip
    if 'power' in df.columns:
        df.loc[df['power'] > 600, 'power'] = 600
    
    # notRepairedDamage 转换为数值
    if 'notRepairedDamage' in df.columns:
        df['notRepairedDamage'] = pd.to_numeric(df['notRepairedDamage'], errors='coerce')
    
    # 4. 删除取值无变化的列
    for col in df.columns:
        if col != 'price':
            unique_count = df[col].nunique()
            if unique_count <= 1:
                logger.info(f"删除取值无变化的列: {col}")
                df = df.drop(columns=[col])
    
    # 5. 缺失值处理（notebook Cell 6）
    # 分类特征填充众数，连续特征填充平均值
    # 注意：这里先填充一次，编码时还会再填充（为了确保一致性）
    cate_cols_temp = [col for col in df.columns if col in ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'notRepairedDamage']]
    num_cols_temp = [col for col in df.columns if col not in cate_cols_temp and col != 'price' and df[col].dtype in ['float64', 'int64']]
    
    # 分类特征填充众数
    for col in cate_cols_temp:
        if col in df.columns and df[col].isna().any():
            mode_value = df[col].mode()
            if len(mode_value) > 0:
                df[col] = df[col].fillna(mode_value[0])
            else:
                # 如果没有众数，填充-1
                df[col] = df[col].fillna(-1)
    
    # 连续特征填充平均值
    for col in num_cols_temp:
        if col in df.columns and df[col].isna().any():
            mean_value = df[col].mean()
            df[col] = df[col].fillna(mean_value)
    
    # 如果创建了name_freq特征，也需要处理缺失值
    if 'name_freq' in df.columns:
        if df['name_freq'].isna().any():
            df['name_freq'] = df['name_freq'].fillna(df['name_freq'].mean())
    
    return df


def feature_engineering(train_df, test_df, cate_cols, num_cols):
    """
    特征工程流程
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        训练数据
    test_df : pd.DataFrame
        测试数据
    cate_cols : list
        类别特征列名列表
    num_cols : list
        数值特征列名列表
    
    Returns:
    --------
    train_df_processed : pd.DataFrame
        处理后的训练数据
    test_df_processed : pd.DataFrame
        处理后的测试数据
    vocab_map : dict
        类别特征词汇映射
    stats : dict
        数值特征统计信息
    cate_cols_final : list
        最终的类别特征列名列表
    num_cols_final : list
        最终的数值特征列名列表
    """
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
    
    # 类别特征处理（在合并数据上处理，确保所有类别值都被编码）
    logger.info("Processing categorical features...")
    df, vocab_map = encode_categories(df, cate_cols_updated)
    
    # 如果创建了 name_freq，添加到 num_cols
    if 'name_freq' in df.columns and 'name_freq' not in num_cols_updated:
        num_cols_updated.append('name_freq')
    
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
    
    # Box-Cox 变换 price（notebook Cell 14）
    # 注意：只在训练集上进行 box-cox 变换，测试集没有 price
    if 'price' in train_df_processed.columns:
        logger.info("Applying Box-Cox transformation to price...")
        from scipy import stats as scipy_stats
        
        # 清理 price 数据：移除无效值
        price_series = train_df_processed['price'].copy()
        
        # 检查并处理无效值
        if price_series.isna().any():
            logger.warning(f"Found {price_series.isna().sum()} NaN values in price, filling with median")
            price_series = price_series.fillna(price_series.median())
        
        # 检查并处理无穷值
        if np.isinf(price_series).any():
            logger.warning(f"Found {np.isinf(price_series).sum()} inf values in price, replacing with max")
            price_series = price_series.replace([np.inf, -np.inf], price_series.replace([np.inf, -np.inf], np.nan).max())
        
        # 检查并处理非正数值
        if (price_series <= 0).any():
            logger.warning(f"Found {(price_series <= 0).sum()} non-positive values in price, adjusting")
            min_positive = price_series[price_series > 0].min() if (price_series > 0).any() else 1.0
            price_series = price_series.clip(lower=min_positive)
        
        # box-cox变换要求数据必须为正数，确保所有值都为正数
        price_series = price_series + 1  # 确保所有值都为正数
        
        # 检查数据是否有效
        if price_series.isna().any() or np.isinf(price_series).any() or (price_series <= 0).any():
            logger.error("Price data still contains invalid values after cleaning!")
            logger.error(f"NaN count: {price_series.isna().sum()}")
            logger.error(f"Inf count: {np.isinf(price_series).sum()}")
            logger.error(f"Non-positive count: {(price_series <= 0).sum()}")
            raise ValueError("Price data contains invalid values that cannot be cleaned")
        
        # 进行box-cox变换
        try:
            fitted_data, fitted_lambda = scipy_stats.boxcox(price_series)
            train_df_processed['price'] = fitted_data
            
            # 保存lambda参数，用于后续逆变换
            boxcox_lambda = fitted_lambda
            boxcox_shift = 1
            logger.info(f"Box-Cox transformation lambda: {fitted_lambda}")
        except Exception as e:
            logger.error(f"Box-Cox transformation failed: {e}")
            logger.error(f"Price statistics: min={price_series.min()}, max={price_series.max()}, mean={price_series.mean()}, std={price_series.std()}")
            logger.error(f"Price value counts (first 10):\n{price_series.value_counts().head(10)}")
            raise
    else:
        boxcox_lambda = None
        boxcox_shift = None
    
    # 构建 cate_dims（用于模型）
    cate_dims = {}
    for col in cate_cols_updated:
        if col in vocab_map:
            cate_dims[col] = vocab_map[col]['vocab_size']
    
    logger.info("Feature engineering completed.")
    logger.info(f"Final cate_cols: {cate_cols_updated}")
    logger.info(f"Final num_cols: {num_cols_updated}")
    
    return train_df_processed, test_df_processed, vocab_map, stats, cate_cols_updated, num_cols_updated, cate_dims, boxcox_lambda, boxcox_shift


def train_lgb(train_df, val_df, cate_cols, num_cols):
    """
    训练 LightGBM 模型（如果可用）
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        训练数据
    val_df : pd.DataFrame
        验证数据
    cate_cols : list
        类别特征列名列表
    num_cols : list
        数值特征列名列表
    
    Returns:
    --------
    model : lgb.Booster or None
        训练好的模型，如果 lgb 不可用则返回 None
    val_pred : np.ndarray or None
        验证集预测结果
    val_mae : float or None
        验证集 MAE
    """
    try:
        import lightgbm as lgb
        from sklearn.metrics import mean_absolute_error
        
        logger.info("Training LightGBM model...")
        
        # 准备特征
        feature_cols = cate_cols + num_cols
        X_train = train_df[feature_cols]
        y_train = train_df['price']
        X_val = val_df[feature_cols]
        y_val = val_df['price']
        
        # 训练模型
        train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=cate_cols)
        val_data = lgb.Dataset(X_val, label=y_val, categorical_feature=cate_cols, reference=train_data)
        
        params = {
            'objective': 'regression',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': 0
        }
        
        model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            num_boost_round=100,
            callbacks=[lgb.early_stopping(stopping_rounds=10), lgb.log_evaluation(period=10)]
        )
        
        # 预测
        val_pred = model.predict(X_val, num_iteration=model.best_iteration)
        val_mae = mean_absolute_error(y_val, val_pred)
        
        logger.info(f"LightGBM Val MAE: {val_mae:.4f}")
        return model, val_pred, val_mae
        
    except ImportError:
        logger.warning("LightGBM not available, skipping LGB training")
        return None, None, None


def train_cat(train_df, val_df, cate_cols, num_cols):
    """
    训练 CatBoost 模型（如果可用）
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        训练数据
    val_df : pd.DataFrame
        验证数据
    cate_cols : list
        类别特征列名列表
    num_cols : list
        数值特征列名列表
    
    Returns:
    --------
    model : catboost.CatBoostRegressor or None
        训练好的模型，如果 catboost 不可用则返回 None
    val_pred : np.ndarray or None
        验证集预测结果
    val_mae : float or None
        验证集 MAE
    """
    try:
        from catboost import CatBoostRegressor
        from sklearn.metrics import mean_absolute_error
        
        logger.info("Training CatBoost model...")
        
        # 准备特征
        feature_cols = cate_cols + num_cols
        X_train = train_df[feature_cols]
        y_train = train_df['price']
        X_val = val_df[feature_cols]
        y_val = val_df['price']
        
        # 训练模型
        model = CatBoostRegressor(
            iterations=100,
            learning_rate=0.1,
            depth=6,
            loss_function='MAE',
            eval_metric='MAE',
            cat_features=cate_cols,
            verbose=False
        )
        
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=10
        )
        
        # 预测
        val_pred = model.predict(X_val)
        val_mae = mean_absolute_error(y_val, val_pred)
        
        logger.info(f"CatBoost Val MAE: {val_mae:.4f}")
        return model, val_pred, val_mae
        
    except ImportError:
        logger.warning("CatBoost not available, skipping CatBoost training")
        return None, None, None


def train_mlp_model(train_df, val_df, cate_cols, num_cols, cate_dims, config, test_df=None, test_loader=None):
    """
    训练 MLP 模型
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        训练数据
    val_df : pd.DataFrame
        验证数据
    cate_cols : list
        类别特征列名列表
    num_cols : list
        数值特征列名列表
    cate_dims : dict
        类别特征维度字典
    config : dict
        训练配置
    test_df : pd.DataFrame, optional
        测试数据（用于 KFold 模式）
    test_loader : DataLoader, optional
        测试数据加载器（用于 KFold 模式）
    
    Returns:
    --------
    model : nn.Module
        训练好的模型
    val_pred : np.ndarray
        验证集预测结果
    val_mae : float
        验证集 MAE
    oof_pre : np.ndarray, optional
        Out-of-fold 预测（仅当 use_kfold=True 时）
    train_pre_eval : np.ndarray, optional
        训练集 eval 模式预测（仅当 use_kfold=True 时）
    y_pre : np.ndarray, optional
        测试集预测（仅当 use_kfold=True 时）
    """

    logger.info("Training MLP model...")

    # Prepare training config for train_mlp
    train_config = {
        'cate_cols': cate_cols,
        'num_cols': num_cols,
        'cate_dims': cate_dims,
        'model_config': config.get('mlp_config', {}),
        'batch_size': config.get('batch_size', 512),
        'epochs': config.get('epochs', 15),
        'lr': config.get('lr', 0.001),
        'device': config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'),
        'use_kfold': config.get('use_kfold', False),
        'n_folds': config.get('n_folds', 5),
        'early_stopping': config.get('early_stopping', None),
        'model_save_dir': config.get('model_save_dir', None),
        'weight_decay': config.get('weight_decay', 0),
        'use_scheduler': config.get('use_scheduler', False),
        'scheduler_patience': config.get('scheduler_patience', 3),
        'scheduler_factor': config.get('scheduler_factor', 0.5),
        'early_stopping_patience': config.get('early_stopping_patience', 5),
        'early_stopping_min_delta': config.get('early_stopping_min_delta', 0.0001),
        'seed': config.get('seed', None),
        'deterministic': config.get('deterministic', False),
        'use_ema': config.get('use_ema', False),
        'ema_decay': config.get('ema_decay', 0.999),
        'use_swa': config.get('use_swa', False),
        'swa_start': config.get('swa_start', None),
        'swa_update_bn': config.get('swa_update_bn', False),
        'kfold_seed': config.get('kfold_seed', None),
        'boxcox_lambda': config.get('boxcox_lambda', None),  # 添加 Box-Cox 参数
        'boxcox_shift': config.get('boxcox_shift', 1),  # 添加 Box-Cox 参数
    }

    # Train model
    model, val_mae, oof_pre, train_pre_eval, y_pre = train_mlp(
        train_df, val_df, train_config, test_df=test_df, test_loader=test_loader
    )

    # Validation predictions
    val_loader = get_dataloader(
        val_df, cate_cols, num_cols,
        batch_size=train_config['batch_size'],
        num_workers=0,
        shuffle=False
    )
    val_pred = test_model(model, val_loader, device=train_config['device'])

    if train_config['use_kfold']:
        return model, val_pred, val_mae, oof_pre, train_pre_eval, y_pre
    else:
        return model, val_pred, val_mae


def predict_test(model, test_df, cate_cols, num_cols, cate_dims, batch_size, device):
    """
    Run inference on the test set
    """
    test_loader = get_dataloader(
        test_df, cate_cols, num_cols,
        batch_size=batch_size,
        num_workers=0,
        shuffle=False
    )

    model.eval()
    pred_list = []
    device_t = torch.device(device)
    with torch.no_grad():
        for data in test_loader:
            for key in data.keys():
                data[key] = data[key].to(device_t)
            x_cat = {col: data[col].long() for col in cate_dims.keys() if col in data}
            x_num = torch.stack([data[col] for col in num_cols], dim=-1) if len(num_cols) > 0 else None
            y_pred = model(x_cat if len(x_cat) > 0 else None, x_num)
            pred_list.extend(y_pred.squeeze(-1).cpu().numpy())
    return np.array(pred_list)


def save_results(test_df_original, predictions, output_path):
    """Save prediction results to csv"""
    logger.info(f"Saving results to {output_path}...")
    res_df = pd.DataFrame()
    res_df['SaleID'] = test_df_original['SaleID']
    res_df['price'] = predictions
    res_df.to_csv(output_path, index=False)
    logger.info("Results saved.")


def main():
    """
    ??????????
    """
    # ========== ?? ==========
    config = {
        "train_path": "/data/luxk/iml_deep_learning_baseline/used_car_train_20200313.csv",
        "test_path": "/data/luxk/iml_deep_learning_baseline/used_car_testB_20200421.csv",
        "output_path": "./submission.csv",
        "num_cols": [
            'power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10',
            'v_11', 'v_12', 'v_13', 'v_14', 'log_power', 'log_kilometer', 'power_per_year', 'km_per_year'
        ],
        "cate_cols": ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'notRepairedDamage'],
        "mlp_config": {
            "embedding_dim": 16,
            "hidden_units": [512, 256, 128, 64],
            "dropout_rates": 0.1,
            "batch_norm": False,
            "mlp_type": "residual",
            "activation": "GELU",
            "use_layer_norm": True,
        },
        "batch_size": 256,
        "epochs": 40,
        "lr": 0.0007,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "seed_list": [42, 2024, 3407],
        "seed_ensemble_method": "equal",
        "seed": 42,
        "split_seed": 42,
        "kfold_seed": 42,
        "deterministic": False,
        "use_ema": True,
        "ema_decay": 0.999,
        "use_swa": False,
        "swa_start": None,
        "swa_update_bn": False,
        "use_kfold": True,
        "n_folds": 5,
        "early_stopping": {
            "patience": 7,
            "min_delta": 0.0001
        },
        "use_scheduler": True,
        "scheduler_patience": 2,
        "scheduler_factor": 0.5,
        "weight_decay": 1e-5,
        "early_stopping_patience": 7,
        "early_stopping_min_delta": 0.0001,
        "model_save_dir": "./checkpoints",
        "train_lgb": False,
        "train_cat": False,
    }

    # ========== 1. ???? ==========
    train_df, test_df = load_data(config['train_path'], config['test_path'])
    test_df_original = test_df.copy()

    # ========== 2. ???? ==========
    train_df_processed, test_df_processed, vocab_map, stats, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering(
        train_df, test_df, config['cate_cols'], config['num_cols']
    )

    config['boxcox_lambda'] = boxcox_lambda
    config['boxcox_shift'] = boxcox_shift

    # ========== 3. ????????? ==========
    train_df_split, val_df_split = train_test_split(
        train_df_processed,
        test_size=0.2,
        random_state=config.get('split_seed', 42),
        shuffle=True
    )
    train_df_split = train_df_split.reset_index(drop=True)
    val_df_split = val_df_split.reset_index(drop=True)
    logger.info(f"Train size: {len(train_df_split)}, Val size: {len(val_df_split)}")

    # ========== 4. ???? ==========
    all_predictions = []
    all_maes = []

    if config.get('train_lgb', False):
        lgb_model, lgb_val_pred, lgb_val_mae = train_lgb(
            train_df_split, val_df_split, cate_cols_final, num_cols_final
        )
        if lgb_model is not None:
            all_predictions.append(lgb_val_pred)
            all_maes.append(lgb_val_mae)

    if config.get('train_cat', False):
        cat_model, cat_val_pred, cat_val_mae = train_cat(
            train_df_split, val_df_split, cate_cols_final, num_cols_final
        )
        if cat_model is not None:
            all_predictions.append(cat_val_pred)
            all_maes.append(cat_val_mae)

    test_loader_for_kfold = None
    if config.get('use_kfold', False):
        test_loader_for_kfold = get_dataloader(
            test_df_processed, cate_cols_final, num_cols_final,
            batch_size=config.get('batch_size', 512),
            num_workers=0,
            shuffle=False
        )

    seed_list = config.get('seed_list') or [config.get('seed', 42)]
    seed_ensemble_method = config.get('seed_ensemble_method', 'equal')

    mlp_val_preds = []
    mlp_val_maes = []
    mlp_test_preds = []
    mlp_oof_list = []
    mlp_train_eval_list = []

    for seed_idx, seed in enumerate(seed_list):
        logger.info(f"Training MLP with seed {seed} ({seed_idx + 1}/{len(seed_list)})")
        config['seed'] = int(seed)

        mlp_result = train_mlp_model(
            train_df_split, val_df_split, cate_cols_final, num_cols_final, cate_dims, config,
            test_df=test_df_processed if config.get('use_kfold', False) else None,
            test_loader=test_loader_for_kfold
        )

        if len(mlp_result) == 6:
            mlp_model, mlp_val_pred, _, mlp_oof_pre, mlp_train_pre_eval, mlp_y_pre = mlp_result
        else:
            mlp_model, mlp_val_pred, _ = mlp_result[:3]
            mlp_oof_pre, mlp_train_pre_eval, mlp_y_pre = None, None, None

        seed_val_mae = mean_absolute_error(val_df_split['price'], mlp_val_pred)
        logger.info(f"Seed {seed} Val MAE (holdout): {seed_val_mae:.6f}")

        mlp_val_preds.append(mlp_val_pred)
        mlp_val_maes.append(seed_val_mae)

        if config.get('use_kfold', False) and mlp_y_pre is not None:
            mlp_test_preds.append(mlp_y_pre)
        else:
            mlp_test_pred = predict_test(
                mlp_model, test_df_processed, cate_cols_final, num_cols_final,
                cate_dims, config['batch_size'], config['device']
            )
            mlp_test_preds.append(mlp_test_pred)

        if mlp_oof_pre is not None:
            mlp_oof_list.append(mlp_oof_pre)
        if mlp_train_pre_eval is not None:
            mlp_train_eval_list.append(mlp_train_pre_eval)

    if len(mlp_val_preds) > 1:
        if seed_ensemble_method == 'equal':
            mlp_val_pred = weighted_ensemble(mlp_val_preds, [1.0] * len(mlp_val_preds), method='equal')
        else:
            mlp_val_pred = weighted_ensemble(mlp_val_preds, mlp_val_maes, method=seed_ensemble_method)
    else:
        mlp_val_pred = mlp_val_preds[0]

    mlp_val_mae = mean_absolute_error(val_df_split['price'], mlp_val_pred)

    if len(mlp_test_preds) > 1:
        if seed_ensemble_method == 'equal':
            mlp_test_pred = weighted_ensemble(mlp_test_preds, [1.0] * len(mlp_test_preds), method='equal')
        else:
            mlp_test_pred = weighted_ensemble(mlp_test_preds, mlp_val_maes, method=seed_ensemble_method)
    else:
        mlp_test_pred = mlp_test_preds[0]

    mlp_oof_pre = np.mean(mlp_oof_list, axis=0) if len(mlp_oof_list) > 0 else None
    mlp_train_pre_eval = np.mean(mlp_train_eval_list, axis=0) if len(mlp_train_eval_list) > 0 else None

    all_predictions.append(mlp_val_pred)
    all_maes.append(mlp_val_mae)

    train_mae_eval = None
    if config.get('use_kfold', False) and mlp_train_pre_eval is not None and mlp_oof_pre is not None:
        from scipy.special import inv_boxcox

        boxcox_lambda = config.get('boxcox_lambda')
        boxcox_shift = config.get('boxcox_shift', 1)

        full_train_df = pd.concat([train_df_split, val_df_split], axis=0).reset_index(drop=True)
        train_pre_eval_ori = inv_boxcox(mlp_train_pre_eval, boxcox_lambda) - boxcox_shift
        train_price_ori = inv_boxcox(full_train_df['price'], boxcox_lambda) - boxcox_shift

        train_mae_eval = mean_absolute_error(train_price_ori, train_pre_eval_ori)
        logger.info("=" * 60)
        logger.info(f"???MAE (eval mode): {train_mae_eval:.2f}")
        oof_pre_ori = inv_boxcox(mlp_oof_pre, boxcox_lambda) - boxcox_shift
        train_mae_train_mode = mean_absolute_error(train_price_ori, oof_pre_ori)
        logger.info(f"???MAE (training mode, ???): {train_mae_train_mode:.2f}")
        logger.info("=" * 60)
        
        # Generate model performance visualization (D)
        try:
            from visualize.visualize_model_performance import plot_model_performance
            logger.info("Generating model performance visualization (D)...")
            plot_model_performance(
                train_price_ori, 
                train_pre_eval_ori, 
                oof_pred=oof_pre_ori, 
                output_dir='./pictures'
            )
            logger.info("Model performance visualization (D) generated successfully!")
        except Exception as e:
            logger.warning(f"Failed to generate model performance visualization: {e}")
            logger.warning("You can generate it manually later using visualize.plot_model_performance()")

    logger.info("Ensembling predictions...")
    if len(all_predictions) > 1:
        ensemble_val_pred = weighted_ensemble(all_predictions, all_maes, method='inverse')
        logger.info(f"Ensemble predictions from {len(all_predictions)} models")
    else:
        ensemble_val_pred = all_predictions[0]

    ensemble_val_mae = mean_absolute_error(val_df_split['price'], ensemble_val_pred)
    logger.info(f"Ensemble Val MAE (box-cox space): {ensemble_val_mae:.4f}")

    if config.get('boxcox_lambda') is not None:
        from scipy.special import inv_boxcox
        boxcox_lambda = config['boxcox_lambda']
        boxcox_shift = config['boxcox_shift']
        ensemble_val_pred_ori = inv_boxcox(ensemble_val_pred, boxcox_lambda) - boxcox_shift
        val_price_ori = inv_boxcox(val_df_split['price'], boxcox_lambda) - boxcox_shift
        ensemble_val_mae_ori = mean_absolute_error(val_price_ori, ensemble_val_pred_ori)
        logger.info(f"Ensemble Val MAE (original space): {ensemble_val_mae_ori:.4f}")

    # ========== 6. ????? ==========
    ensemble_test_pred = mlp_test_pred
    if config.get('use_kfold', False):
        logger.info("Using KFold test predictions (seed ensemble)")
    else:
        logger.info("Using MLP seed ensemble test predictions")

    if config.get('boxcox_lambda') is not None:
        from scipy.special import inv_boxcox
        boxcox_lambda = config['boxcox_lambda']
        boxcox_shift = config['boxcox_shift']
        ensemble_test_pred_ori = inv_boxcox(ensemble_test_pred, boxcox_lambda) - boxcox_shift
    else:
        ensemble_test_pred_ori = ensemble_test_pred

    save_results(test_df_original, ensemble_test_pred_ori, config['output_path'])
    logger.info("Training pipeline completed!")


if __name__ == '__main__':
    main()
