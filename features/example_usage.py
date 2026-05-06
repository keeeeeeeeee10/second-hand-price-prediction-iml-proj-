"""
特征工程模块使用示例
展示如何使用 time_features, categorical, numerical 模块
"""

import pandas as pd
from .time_features import add_time_features
from .categorical import encode_categories
from .numerical import process_numerical


def example_feature_engineering_pipeline(df, cate_cols, num_cols, 
                                         stats=None, method='minmax'):
    """
    完整的特征工程流程示例
    
    Parameters:
    -----------
    df : pd.DataFrame
        输入数据框
    cate_cols : list
        类别特征列名列表
    num_cols : list
        数值特征列名列表
    stats : dict, optional
        预计算的统计信息（用于测试集，防止data leakage）
    method : str, default 'minmax'
        数值特征标准化方法
    
    Returns:
    --------
    df : pd.DataFrame
        处理后的数据框
    vocab_map : dict
        类别特征的词汇映射
    stats : dict
        数值特征的统计信息
    """
    df = df.copy()
    
    # Step 1: 时间特征处理
    if 'regDate' in df.columns and 'creatDate' in df.columns:
        df = add_time_features(df)
        # 如果创建了时间特征，可以将其添加到 num_cols
        if 'car_age_years' in df.columns and 'car_age_years' not in num_cols:
            num_cols = num_cols + ['car_age_years', 'car_age_days']
    
    # Step 2: 类别特征处理
    df, vocab_map = encode_categories(df, cate_cols)
    # 如果创建了 name_freq，将其添加到 num_cols
    if 'name_freq' in df.columns and 'name_freq' not in num_cols:
        num_cols = num_cols + ['name_freq']
    
    # Step 3: 数值特征处理
    df, stats = process_numerical(df, num_cols, stats=stats, method=method)
    
    return df, vocab_map, stats


# 使用示例：
if __name__ == '__main__':
    # 假设有训练数据
    # train_df = pd.read_csv('train.csv')
    # test_df = pd.read_csv('test.csv')
    
    # cate_cols = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'notRepairedDamage']
    # num_cols = ['power', 'kilometer', 'v_0', 'v_1', ...]
    
    # # 在训练集上处理（计算统计信息）
    # train_df_processed, vocab_map, stats = example_feature_engineering_pipeline(
    #     train_df, cate_cols, num_cols, stats=None, method='minmax'
    # )
    
    # # 在测试集上处理（使用训练集的统计信息，防止data leakage）
    # test_df_processed, _, _ = example_feature_engineering_pipeline(
    #     test_df, cate_cols, num_cols, stats=stats, method='minmax'
    # )
    
    pass

