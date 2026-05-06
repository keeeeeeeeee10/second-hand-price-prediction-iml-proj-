"""
数值特征处理模块
包括：power clip、fillna、min-max/standardize
"""

import pandas as pd
import numpy as np


def process_numerical(df, num_cols, stats=None, method='minmax'):
    """
    对数值特征进行处理
    
    Parameters:
    -----------
    df : pd.DataFrame
        输入数据框
    num_cols : list
        数值特征列名列表
    stats : dict, optional
        预计算的统计信息（用于防止data leakage），格式为：
        {
            'min': {col: value},
            'max': {col: value},
            'mean': {col: value},
            'std': {col: value}
        }
        如果为None，则从当前数据计算
    method : str, default 'minmax'
        标准化方法：'minmax' 或 'standardize'
    
    Returns:
    --------
    df : pd.DataFrame
        处理后的数据框
    stats : dict
        统计信息字典，包含 min, max, mean, std 等
    """
    df = df.copy()
    
    # 初始化统计信息字典
    if stats is None:
        stats = {
            'min': {},
            'max': {},
            'mean': {},
            'std': {}
        }
    
    # 1. 异常值处理：power clip（将power > 600的值截断至600）
    if 'power' in df.columns and 'power' in num_cols:
        df.loc[df['power'] > 600, 'power'] = 600
        # 也可以处理负值
        df.loc[df['power'] < 0, 'power'] = 0
    
    # 2. 处理每个数值特征
    for col in num_cols:
        if col not in df.columns:
            continue
        
        # 2.1 填充缺失值（notebook 中在归一化前填充0）
        # 注意：notebook Cell 13 中是 fillna(0)，不是 fillna(mean)
        if df[col].isna().any():
            df[col] = df[col].fillna(0)
        
        # 2.2 计算统计信息（如果还没有，用于标准化）
        # 注意：如果 stats 中已有该列的统计信息，则使用已有的（防止data leakage）
        # 如果没有，则从当前数据计算并保存
        if col not in stats['min']:
            stats['min'][col] = df[col].min()
            stats['max'][col] = df[col].max()
            if col not in stats['mean']:
                stats['mean'][col] = df[col].mean()
            if col not in stats['std']:
                stats['std'][col] = df[col].std()
        
        # 2.3 标准化/归一化
        # 使用 stats 中保存的统计信息（可能是预计算的，也可能是刚计算的）
        if method == 'minmax':
            # Min-Max 归一化：[0, 1]
            min_val = stats['min'][col]
            max_val = stats['max'][col]
            if max_val - min_val > 0:
                df[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                # 如果最大值等于最小值，设为0
                df[col] = 0
        elif method == 'standardize':
            # Z-score 标准化：均值0，标准差1
            mean_val = stats['mean'][col]
            std_val = stats['std'][col]
            if std_val > 0:
                df[col] = (df[col] - mean_val) / std_val
            else:
                # 如果标准差为0，设为0
                df[col] = 0
        else:
            raise ValueError(f"Unknown method: {method}. Use 'minmax' or 'standardize'")
    
    return df, stats

