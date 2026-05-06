"""
类别特征处理模块
包括：name_freq、Label Encoding、缺失填充
"""

import pandas as pd
import numpy as np
from collections import defaultdict


def encode_categories(df, cate_cols):
    """
    对类别特征进行编码处理
    
    Parameters:
    -----------
    df : pd.DataFrame
        输入数据框
    cate_cols : list
        类别特征列名列表
    
    Returns:
    --------
    df : pd.DataFrame
        处理后的数据框
    vocab_map : dict
        词汇映射字典，格式为 {col_name: {'vocab_size': int}}
    """
    df = df.copy()
    vocab_map = defaultdict(dict)
    
    # 1. 处理 name 特征：计算 name_freq（name的频度）
    if 'name' in df.columns:
        # 计算name的频度作为新特征
        name_counts = df['name'].value_counts().to_dict()
        df['name_freq'] = df['name'].map(name_counts)
        # 删除原始name列
        df = df.drop(columns=['name'])
    
    # 2. 对每个类别特征进行 Label Encoding
    for col in cate_cols:
        if col not in df.columns:
            continue
            
        # 缺失值填充为 '-1'（字符串格式，用于后续编码）
        df[col] = df[col].fillna('-1')
        
        # 获取唯一值并创建映射字典
        unique_values = df[col].unique()
        map_dict = dict(zip(unique_values, range(len(unique_values))))
        
        # Label Encoding：将类别值映射为整数
        df[col] = df[col].map(map_dict)
        
        # 保存词汇表大小到 vocab_map
        vocab_map[col]['vocab_size'] = len(map_dict)
    
    # 3. 如果创建了 name_freq 特征，处理其缺失值
    if 'name_freq' in df.columns:
        if df['name_freq'].isna().any():
            df['name_freq'] = df['name_freq'].fillna(df['name_freq'].mean())
    
    return df, vocab_map

