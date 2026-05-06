"""
时间特征处理模块
包括：regDate/creatDate处理、car_age_years、car_age_days、clip/fillna
"""

import pandas as pd
import numpy as np


def add_time_features(df):
    """
    添加时间相关特征
    
    Parameters:
    -----------
    df : pd.DataFrame
        输入数据框，需要包含 regDate 和 creatDate 列
    
    Returns:
    --------
    df : pd.DataFrame
        添加了时间特征后的数据框
    """
    df = df.copy()
    
    # 确保 regDate 和 creatDate 存在
    if 'regDate' not in df.columns or 'creatDate' not in df.columns:
        raise ValueError("数据框必须包含 'regDate' 和 'creatDate' 列")
    
    # 将日期转换为 datetime 格式（假设是整数格式，如 20160101）
    if df['regDate'].dtype != 'datetime64[ns]':
        df['regDate'] = pd.to_datetime(df['regDate'].astype(str), format='%Y%m%d', errors='coerce')
    
    if df['creatDate'].dtype != 'datetime64[ns]':
        df['creatDate'] = pd.to_datetime(df['creatDate'].astype(str), format='%Y%m%d', errors='coerce')
    
    # 计算车龄（以年为单位）
    # car_age_years = (creatDate - regDate) / 365.25
    df['car_age_years'] = (df['creatDate'] - df['regDate']).dt.days / 365.25
    
    # 计算车龄（以天为单位）
    df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
    
    # 处理异常值：clip 到合理范围
    # 车龄不应该为负数，也不应该过大（比如超过50年）
    df['car_age_years'] = df['car_age_years'].clip(lower=0, upper=50)
    df['car_age_days'] = df['car_age_days'].clip(lower=0, upper=18250)  # 50年 = 18250天
    
    # 填充缺失值（如果日期转换失败导致NaN）
    df['car_age_years'] = df['car_age_years'].fillna(df['car_age_years'].median())
    df['car_age_days'] = df['car_age_days'].fillna(df['car_age_days'].median())
    
    return df

