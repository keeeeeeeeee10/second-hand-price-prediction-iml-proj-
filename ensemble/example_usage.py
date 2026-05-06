"""
集成模块使用示例
展示如何使用 weighted_ensemble 函数
"""

import numpy as np
from .ensemble import weighted_ensemble, simple_average, median_ensemble


def example_usage():
    """
    使用示例
    """
    # 假设有 5 个 fold 的模型预测结果
    n_samples = 1000
    n_folds = 5
    
    # 生成模拟预测结果（实际使用时，这些应该是真实的模型预测）
    preds = []
    maes = []
    
    for fold_idx in range(n_folds):
        # 模拟预测结果（实际应该从模型预测得到）
        pred = np.random.randn(n_samples) * 10 + 100
        preds.append(pred)
        
        # 模拟每个 fold 的验证集 MAE（实际应该从验证集计算得到）
        mae = 500 + np.random.randn() * 50  # 假设 MAE 在 450-550 之间
        maes.append(mae)
    
    # 方法1：使用加权集成（根据 MAE）
    # MAE 越小，权重越大
    final_pred_weighted = weighted_ensemble(preds, maes, method='inverse')
    print(f"Weighted ensemble (inverse) prediction shape: {final_pred_weighted.shape}")
    
    # 方法2：使用平方倒数加权（更强调好模型）
    final_pred_squared = weighted_ensemble(preds, maes, method='inverse_squared')
    
    # 方法3：使用 softmax 加权
    final_pred_softmax = weighted_ensemble(preds, maes, method='softmax')
    
    # 方法4：简单平均（不根据 MAE 加权）
    final_pred_average = simple_average(preds)
    
    # 方法5：中位数集成（对异常值更鲁棒）
    final_pred_median = median_ensemble(preds)
    
    print(f"\nExample MAEs: {maes}")
    print(f"Using inverse weighting, better models (lower MAE) get higher weights")


# 实际使用场景示例
def real_world_example():
    """
    真实使用场景示例
    假设你已经训练了多个 fold 的模型，并得到了预测结果
    """
    # 假设你已经有了：
    # 1. 多个 fold 的模型预测结果
    # 2. 每个 fold 的验证集 MAE
    
    # 示例：5-fold 交叉验证的结果
    fold_predictions = [
        np.array([...]),  # fold 1 的预测结果
        np.array([...]),  # fold 2 的预测结果
        np.array([...]),  # fold 3 的预测结果
        np.array([...]),  # fold 4 的预测结果
        np.array([...]),  # fold 5 的预测结果
    ]
    
    fold_maes = [
        520.5,  # fold 1 的验证集 MAE
        515.2,  # fold 2 的验证集 MAE
        518.8,  # fold 3 的验证集 MAE
        512.3,  # fold 4 的验证集 MAE（最好的）
        519.1,  # fold 5 的验证集 MAE
    ]
    
    # 使用加权集成
    final_prediction = weighted_ensemble(fold_predictions, fold_maes, method='inverse')
    
    return final_prediction


if __name__ == '__main__':
    example_usage()

