"""
集成（Ensemble）模块
用于将多个模型的预测结果进行加权平均
"""

import numpy as np
from typing import List, Union


def weighted_ensemble(preds: List[np.ndarray], maes: List[float], method: str = 'inverse') -> np.ndarray:
    """
    根据 MAE 对多个模型的预测结果进行加权平均
    
    Parameters:
    -----------
    preds : List[np.ndarray]
        多个模型的预测结果列表，每个元素是一个 numpy array
        所有预测结果的 shape 应该相同
    maes : List[float]
        每个模型对应的验证集 MAE 列表，长度应该与 preds 相同
        MAE 越小，模型越好，权重越大
    method : str, default 'inverse'
        加权方法：
        - 'inverse': 权重 = 1 / MAE（MAE越小，权重越大）
        - 'inverse_squared': 权重 = 1 / MAE^2（更强调好模型）
        - 'softmax': 使用 softmax 归一化权重
        - 'equal': 简单平均（忽略 MAE）
    
    Returns:
    --------
    np.ndarray
        加权平均后的最终预测结果
    """
    if len(preds) != len(maes):
        raise ValueError(f"preds 和 maes 的长度必须相同，got {len(preds)} and {len(maes)}")
    
    if len(preds) == 0:
        raise ValueError("preds 列表不能为空")
    
    # 检查所有预测结果的 shape 是否相同
    shapes = [pred.shape for pred in preds]
    if len(set(shapes)) > 1:
        raise ValueError(f"所有预测结果的 shape 必须相同，got {shapes}")
    
    # 确保 MAE 都是正数
    maes = np.array(maes)
    if np.any(maes <= 0):
        raise ValueError("所有 MAE 值必须大于 0")
    
    # 计算权重
    if method == 'inverse':
        # 权重 = 1 / MAE
        weights = 1.0 / maes
    elif method == 'inverse_squared':
        # 权重 = 1 / MAE^2（更强调好模型）
        weights = 1.0 / (maes ** 2)
    elif method == 'softmax':
        # 使用 softmax：先转换为负数（MAE越小，权重越大）
        # 使用负的 MAE 作为 logits
        negative_maes = -maes
        # 减去最大值以提高数值稳定性
        exp_weights = np.exp(negative_maes - np.max(negative_maes))
        weights = exp_weights / np.sum(exp_weights)
    elif method == 'equal':
        # 简单平均
        weights = np.ones(len(maes))
    else:
        raise ValueError(f"Unknown method: {method}. Use 'inverse', 'inverse_squared', 'softmax', or 'equal'")
    
    # 归一化权重（确保权重和为1）
    weights = weights / np.sum(weights)
    
    # 加权平均
    final_pred = np.zeros_like(preds[0])
    for pred, weight in zip(preds, weights):
        final_pred += pred * weight
    
    return final_pred


def simple_average(preds: List[np.ndarray]) -> np.ndarray:
    """
    简单平均集成（所有模型权重相等）
    
    Parameters:
    -----------
    preds : List[np.ndarray]
        多个模型的预测结果列表
    
    Returns:
    --------
    np.ndarray
        平均后的预测结果
    """
    return weighted_ensemble(preds, maes=[1.0] * len(preds), method='equal')


def median_ensemble(preds: List[np.ndarray]) -> np.ndarray:
    """
    中位数集成（对每个样本取中位数）
    
    Parameters:
    -----------
    preds : List[np.ndarray]
        多个模型的预测结果列表
    
    Returns:
    --------
    np.ndarray
        中位数集成后的预测结果
    """
    if len(preds) == 0:
        raise ValueError("preds 列表不能为空")
    
    # 检查所有预测结果的 shape 是否相同
    shapes = [pred.shape for pred in preds]
    if len(set(shapes)) > 1:
        raise ValueError(f"所有预测结果的 shape 必须相同，got {shapes}")
    
    # 将所有预测结果堆叠
    stacked_preds = np.stack(preds, axis=0)  # shape: [n_models, n_samples, ...]
    
    # 对每个样本取中位数
    final_pred = np.median(stacked_preds, axis=0)
    
    return final_pred

