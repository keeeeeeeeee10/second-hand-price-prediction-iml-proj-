"""
绘制 "Absolute Error vs. Price Bin" 图
按真实价格分箱，展示每个价位段的 MAE，用于分析不同方法在哪些价位段表现更好
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import torch

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 尝试导入 MLP 相关模块
try:
    from compute_oof_mae import (
        feature_engineering, 
        infer_model_config_from_checkpoint,
        load_model_from_checkpoint,
        get_dataloader,
        test_model,
        inv_boxcox
    )
    from sklearn.model_selection import KFold
    MLP_AVAILABLE = True
except ImportError as e:
    print(f"Warning: MLP modules not available: {e}")
    MLP_AVAILABLE = False

# 配置
TRAIN_PATH = "/data/luxk/iml_deep_learning_baseline/used_car_train_20200313.csv"
LINEAR_OOF_PATH = "/data/luxk/IML-Project/linear_oof_predictions.npy"  # Linear OOF 预测路径
SVR_OOF_PATH = "/data/luxk/IML-Project/svr_oof_predictions.npy"  # SVR OOF 预测路径
MLP_CHECKPOINT_DIR = "./checkpoints"
OUTPUT_PATH = "fig_mae_by_price_bin.png"
N_BINS = 10  # 分箱数量


def load_linear_oof_predictions(oof_path):
    """加载 Linear 的 OOF 预测"""
    if oof_path and os.path.exists(oof_path):
        return np.load(oof_path)
    return None


def load_svr_oof_predictions(oof_path):
    """加载 SVR 的 OOF 预测"""
    if oof_path and os.path.exists(oof_path):
        return np.load(oof_path)
    return None


def compute_mlp_oof_predictions(train_df, device='cuda:1', n_folds=5, kfold_seed=42):
    """
    从 checkpoints 计算 MLP 的 OOF 预测（原始空间）
    
    返回：
        oof_pred_original: 原始空间的 OOF 预测，长度与 train_df 一致（seller==1 的样本为 NaN）
        original_indices: 处理后的数据对应的原始 train_df 索引
    """
    if not MLP_AVAILABLE:
        return None
    
    print("Computing MLP OOF predictions from checkpoints...")
    
    # 保存原始 train_df 的索引和 price（用于后续对齐）
    train_df_original = train_df.copy()
    original_price = train_df_original['price'].values.copy()
    
    # 在特征工程之前，手动建立索引映射
    # feature_engineering 会删除 seller==1 的训练集样本
    # 我们需要知道哪些原始样本被保留了
    # 方法：通过比较删除 seller==1 前后的数据来建立映射
    train_df_before = train_df_original.copy()
    train_df_after = train_df_before[~((train_df_before['seller'] == 1) if 'seller' in train_df_before.columns else pd.Series([False] * len(train_df_before)))].reset_index(drop=True)
    
    # 建立映射：train_df_after 的每一行对应 train_df_before 的哪个索引
    # 使用 reset_index 保存原始索引
    train_df_before_with_idx = train_df_before.reset_index()
    train_df_after_with_idx = train_df_after.reset_index()
    
    # 通过合并来建立映射（使用所有列作为键，但主要依赖 price 和 seller）
    # 更简单的方法：使用 reset_index 保存的原始索引
    if 'index' in train_df_after_with_idx.columns:
        processed_to_original_idx = train_df_after_with_idx['index'].values
    else:
        # 如果 reset_index 没有保留原始索引，手动建立映射
        # 通过比较 price 和 seller 来匹配
        processed_to_original_idx = []
        for i, row_after in train_df_after.iterrows():
            # 在 train_df_before 中找到匹配的行
            mask = (train_df_before['price'] == row_after['price'])
            if 'seller' in train_df_before.columns:
                mask = mask & (train_df_before['seller'] == row_after.get('seller', 0))
            matches = train_df_before[mask].index
            if len(matches) > 0:
                # 取第一个匹配的索引（如果有多个匹配，取第一个）
                processed_to_original_idx.append(matches[0])
            else:
                # 如果找不到匹配，使用位置索引（不理想，但至少不会出错）
                processed_to_original_idx.append(i)
        processed_to_original_idx = np.array(processed_to_original_idx)
    
    # 特征工程
    test_df = pd.read_csv("/data/luxk/iml_deep_learning_baseline/used_car_testB_20200421.csv", sep=' ')
    cate_cols = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'notRepairedDamage']
    num_cols = ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 
                'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14', 
                'log_power', 'log_kilometer', 'power_per_year', 'km_per_year']
    
    # 执行特征工程（使用处理后的 train_df_after）
    train_df_processed, test_df_processed, vocab_map, stats, cate_cols_final, num_cols_final, cate_dims, boxcox_lambda, boxcox_shift = feature_engineering(
        train_df_after, test_df, cate_cols, num_cols
    )
    
    if boxcox_lambda is None:
        print("Warning: Box-Cox lambda is None, cannot compute OOF predictions")
        return None
    
    # 验证 processed_to_original_idx 的长度与 train_df_processed 一致
    if len(processed_to_original_idx) != len(train_df_processed):
        print(f"Warning: Index mapping length mismatch: {len(processed_to_original_idx)} vs {len(train_df_processed)}")
        # 如果长度不一致，使用位置索引（不理想，但至少不会出错）
        processed_to_original_idx = np.arange(len(train_df_processed))
    
    # 数据划分（与训练时一致）
    # 在 split 之前，保存 train_df_processed 的索引到原始索引的映射
    # train_df_processed 的索引是 0, 1, 2, ..., len-1
    # 对应的原始索引是 processed_to_original_idx
    
    from sklearn.model_selection import train_test_split
    train_indices, val_indices = train_test_split(
        np.arange(len(train_df_processed)),
        test_size=0.2,
        random_state=42,
        shuffle=True
    )
    
    # 使用这些索引来划分数据
    train_df_split = train_df_processed.iloc[train_indices].reset_index(drop=True)
    val_df_split = train_df_processed.iloc[val_indices].reset_index(drop=True)
    full_df = pd.concat([train_df_split, val_df_split], axis=0).reset_index(drop=True)
    
    # 获取 full_df 对应的原始索引
    # full_df 的第 i 行：
    # - 如果 i < len(train_df_split)，对应 train_indices[i]
    # - 否则对应 val_indices[i - len(train_df_split)]
    full_to_processed_idx = np.concatenate([train_indices, val_indices])
    full_to_original_idx = processed_to_original_idx[full_to_processed_idx]
    
    # KFold 划分
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=kfold_seed)
    splits = list(kf.split(full_df))
    
    # 检查是否存在 seed-specific checkpoints
    seed_list = [42, 2024, 3407]
    has_seed_specific = False
    test_path = os.path.join(MLP_CHECKPOINT_DIR, f'seed_{seed_list[0]}_fold_0.pth')
    if os.path.exists(test_path):
        has_seed_specific = True
        print(f"Found seed-specific checkpoints")
    else:
        seed_list = [None]
        print("Using default checkpoints")
    
    # 存储每个 seed 的 OOF 预测（处理后的数据空间）
    seed_oof_predictions = {}
    
    for seed in seed_list:
        oof_predictions_processed = np.zeros(len(full_df))
        
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            # 加载模型
            if seed is not None and has_seed_specific:
                model_path = os.path.join(MLP_CHECKPOINT_DIR, f'seed_{seed}_fold_{fold_idx}.pth')
            else:
                model_path = os.path.join(MLP_CHECKPOINT_DIR, f'model_fold_{fold_idx}.pth')
            
            if not os.path.exists(model_path):
                print(f"Warning: Checkpoint not found: {model_path}")
                continue
            
            model_config = infer_model_config_from_checkpoint(model_path)
            model = load_model_from_checkpoint(model_path, model_config, num_cols_final, device)
            
            # 处理验证集
            val_df = full_df.iloc[val_idx].reset_index(drop=True).copy()
            cate_dims_loaded = model_config['cate_dims']
            for col in cate_dims_loaded.keys():
                if col in val_df.columns:
                    vocab_size = cate_dims_loaded[col]
                    val_df[col] = val_df[col].fillna(0).clip(lower=0, upper=vocab_size - 1).astype(int)
            
            val_loader = get_dataloader(
                val_df, cate_cols_final, num_cols_final,
                batch_size=512,
                num_workers=0,
                shuffle=False
            )
            val_pred_boxcox = test_model(model, val_loader, device=device)
            oof_predictions_processed[val_idx] = val_pred_boxcox
        
        seed_oof_predictions[seed] = oof_predictions_processed
    
    # Seed ensemble（如果有多 seed）
    if len(seed_oof_predictions) > 1:
        oof_pred_list = list(seed_oof_predictions.values())
        ensemble_oof_pred_boxcox = np.mean(oof_pred_list, axis=0)
    else:
        ensemble_oof_pred_boxcox = list(seed_oof_predictions.values())[0]
    
    # 转换到原始空间
    ensemble_oof_pred_ori = inv_boxcox(ensemble_oof_pred_boxcox, boxcox_lambda) - boxcox_shift
    
    # 将预测映射回原始 train_df 的索引
    # 创建原始长度的数组，初始化为 NaN
    oof_pred_original = np.full(len(train_df_original), np.nan)
    
    # 将处理后的预测映射到原始索引
    for i, original_idx in enumerate(full_to_original_idx):
        if 0 <= original_idx < len(oof_pred_original):
            oof_pred_original[original_idx] = ensemble_oof_pred_ori[i]
    
    print("MLP OOF predictions computed successfully")
    print(f"  Processed data length: {len(full_df)}")
    print(f"  Original data length: {len(train_df_original)}")
    print(f"  Valid predictions: {np.sum(~np.isnan(oof_pred_original))}")
    
    return oof_pred_original  # 返回映射到原始索引的预测


def compute_mae_by_bin(y_true, y_pred, n_bins=10):
    """
    按真实价格分箱，计算每个 bin 的 MAE
    
    Args:
        y_true: 真实价格（原始空间）
        y_pred: 预测价格（原始空间）
        n_bins: 分箱数量
    
    Returns:
        bin_centers: 每个 bin 的中心价格
        bin_maes: 每个 bin 的 MAE
        bin_counts: 每个 bin 的样本数量
    """
    # 使用分位数分箱（更稳定）
    quantiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(y_true, quantiles)
    bin_edges[0] = y_true.min()  # 确保包含最小值
    bin_edges[-1] = y_true.max()  # 确保包含最大值
    
    # 分配样本到 bins
    bin_indices = np.digitize(y_true, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)  # 处理边界情况
    
    bin_centers = []
    bin_maes = []
    bin_counts = []
    
    for i in range(n_bins):
        mask = (bin_indices == i)
        if np.sum(mask) == 0:
            continue
        
        bin_true = y_true[mask]
        bin_pred = y_pred[mask]
        
        # 计算 bin 中心（使用中位数更稳健）
        bin_center = np.median(bin_true)
        bin_mae = mean_absolute_error(bin_true, bin_pred)
        bin_count = np.sum(mask)
        
        bin_centers.append(bin_center)
        bin_maes.append(bin_mae)
        bin_counts.append(bin_count)
    
    return np.array(bin_centers), np.array(bin_maes), np.array(bin_counts)


def plot_mae_by_price_bin_aligned(aligned_data, output_path, n_bins=10):
    """
    绘制按价格分箱的 MAE 曲线（使用对齐后的数据）
    
    关键：所有方法使用相同的原始价格 y_true 进行分箱
    
    Args:
        aligned_data: {method_name: {'y_true': array, 'y_pred': array}} 字典
        output_path: 输出图片路径
        n_bins: 分箱数量
    """
    plt.figure(figsize=(10, 6))
    
    # 定义颜色和样式
    colors = {"Linear": "#1f77b4", "SVR": "#ff7f0e", "MLP": "#2ca02c"}
    markers = {"Linear": "o", "SVR": "s", "MLP": "^"}
    linestyles = {"Linear": "-", "SVR": "--", "MLP": "-"}
    
    # 使用所有方法的 y_true 的并集来确定分箱边界（确保公平比较）
    # 但实际上，由于所有方法应该使用相同的 y_true，我们可以用第一个方法的 y_true
    all_y_true = None
    for method, data in aligned_data.items():
        if all_y_true is None:
            all_y_true = data['y_true']
        else:
            # 验证所有方法的 y_true 是否一致（允许长度不同，但范围应该相似）
            pass
    
    # 使用统一的 y_true 计算分箱边界（基于所有样本）
    if all_y_true is not None:
        quantiles = np.linspace(0, 100, n_bins + 1)
        bin_edges = np.percentile(all_y_true, quantiles)
        bin_edges[0] = all_y_true.min()
        bin_edges[-1] = all_y_true.max()
    else:
        bin_edges = None
    
    for method, data in aligned_data.items():
        y_true = data['y_true']
        y_pred = data['y_pred']
        
        # 计算每个 bin 的 MAE（使用统一的分箱边界）
        if bin_edges is not None:
            # 使用统一的分箱边界
            bin_indices = np.digitize(y_true, bin_edges) - 1
            bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        else:
            # 回退到方法特定的分箱
            quantiles = np.linspace(0, 100, n_bins + 1)
            bin_edges_method = np.percentile(y_true, quantiles)
            bin_edges_method[0] = y_true.min()
            bin_edges_method[-1] = y_true.max()
            bin_indices = np.digitize(y_true, bin_edges_method) - 1
            bin_indices = np.clip(bin_indices, 0, n_bins - 1)
        
        bin_centers = []
        bin_maes = []
        bin_counts = []
        
        for i in range(n_bins):
            mask = (bin_indices == i)
            if np.sum(mask) == 0:
                continue
            
            bin_true = y_true[mask]
            bin_pred = y_pred[mask]
            
            # 计算 bin 中心（使用中位数）
            bin_center = np.median(bin_true)
            bin_mae = mean_absolute_error(bin_true, bin_pred)
            bin_count = np.sum(mask)
            
            bin_centers.append(bin_center)
            bin_maes.append(bin_mae)
            bin_counts.append(bin_count)
        
        if len(bin_centers) == 0:
            print(f"Warning: {method} has no valid bins")
            continue
        
        # 绘制折线图
        plt.plot(
            bin_centers, bin_maes,
            label=method,
            color=colors.get(method, "black"),
            marker=markers.get(method, "o"),
            linestyle=linestyles.get(method, "-"),
            linewidth=2,
            markersize=8,
            markerfacecolor='white',
            markeredgewidth=2
        )
    
    plt.xlabel("Price (Original Space)", fontsize=12)
    plt.ylabel("MAE (Original Space)", fontsize=12)
    plt.title("Absolute Error vs. Price Bin", fontsize=14, fontweight='bold')
    plt.legend(loc='best', frameon=True, fancybox=True, shadow=True)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    print(f"Plot saved to {output_path}")


def main():
    """主函数"""
    print("=" * 60)
    print("Plotting Absolute Error vs. Price Bin")
    print("=" * 60)
    
    # 1. 加载训练数据（获取真实价格）
    print("\n1. Loading training data...")
    train_df = pd.read_csv(TRAIN_PATH, sep=' ')
    print(f"Train data shape: {train_df.shape}")
    
    # 移除无效价格
    train_df = train_df[train_df['price'] > 0].reset_index(drop=True)
    y_true = train_df['price'].values
    
    # 2. 获取各方法的 OOF 预测
    predictions_dict = {}
    
    # Linear
    print("\n2. Loading Linear OOF predictions...")
    linear_pred = load_linear_oof_predictions(LINEAR_OOF_PATH)
    if linear_pred is not None:
        predictions_dict["Linear"] = linear_pred
        print("  ✓ Linear OOF predictions loaded")
    else:
        print("  ✗ Linear OOF predictions not found (set LINEAR_OOF_PATH or run linear_regression_baseline.py)")
    
    # SVR
    print("\n3. Loading SVR OOF predictions...")
    svr_pred = load_svr_oof_predictions(SVR_OOF_PATH)
    if svr_pred is not None:
        predictions_dict["SVR"] = svr_pred
        print("  ✓ SVR OOF predictions loaded")
    else:
        print("  ✗ SVR OOF predictions not found (set SVR_OOF_PATH or run svm_regression.py)")
    
    # MLP
    print("\n4. Computing MLP OOF predictions from checkpoints...")
    if MLP_AVAILABLE:
        mlp_pred = compute_mlp_oof_predictions(train_df)
        if mlp_pred is not None:
            # MLP 预测已经映射到原始 train_df 的索引（seller==1 的样本为 NaN）
            predictions_dict["MLP"] = mlp_pred
            print("  ✓ MLP OOF predictions computed")
        else:
            print("  ✗ MLP OOF predictions computation failed")
    else:
        print("  ✗ MLP modules not available")
    
    # 3. 检查是否有足够的预测数据
    if len(predictions_dict) == 0:
        print("\nError: No OOF predictions available!")
        print("Please:")
        print("  1. Run linear_regression_baseline.py and save OOF predictions")
        print("  2. Run svm_regression.py and save OOF predictions")
        print("  3. Ensure MLP checkpoints are available")
        return
    
    # 4. 对齐数据：所有方法使用相同的原始价格 y_true
    # 关键：使用原始 train_df 的 price 作为统一的 y_true
    aligned_data = {}
    for method, pred in predictions_dict.items():
        if pred is None:
            continue
        
        # 所有方法都使用原始 train_df 的 y_true
        method_y_true = y_true
        
        # 对齐长度（取最小长度）
        min_len = min(len(method_y_true), len(pred))
        method_y_true_aligned = method_y_true[:min_len]
        pred_aligned = pred[:min_len]
        
        # 对于 MLP，需要处理 NaN（seller==1 的样本）
        if method == "MLP":
            # 只保留非 NaN 的样本
            valid_mask = ~np.isnan(pred_aligned)
            method_y_true_aligned = method_y_true_aligned[valid_mask]
            pred_aligned = pred_aligned[valid_mask]
            print(f"  {method}: {np.sum(valid_mask)}/{len(pred_aligned)} valid predictions (removed seller==1 samples)")
        
        aligned_data[method] = {
            'y_true': method_y_true_aligned,
            'y_pred': pred_aligned
        }
    
    # 5. 绘制图表
    print(f"\n5. Plotting MAE by price bin (n_bins={N_BINS})...")
    plot_mae_by_price_bin_aligned(aligned_data, OUTPUT_PATH, n_bins=N_BINS)
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()

