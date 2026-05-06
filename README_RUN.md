# 如何运行训练并查看 MAE 对比

## 运行步骤

### 1. 修改配置（启用 KFold）

在 `run_train.py` 的 `main()` 函数中，修改以下配置：

```python
config = {
    # ... 其他配置 ...
    "use_kfold": True,  # 改为 True，启用 KFold 交叉验证
    "n_folds": 5,       # KFold 折数
    "model_save_dir": "./checkpoints",  # 确保模型保存目录存在
    # ... 其他配置 ...
}
```

### 2. 运行训练

在 `mlp_train` 目录下运行：

```bash
cd /data/luxk/iml_deep_learning_baseline/mlp_train
python run_train.py
```

或者使用绝对路径：

```bash
python /data/luxk/iml_deep_learning_baseline/mlp_train/run_train.py
```

### 3. 查看输出

训练完成后，会在日志中看到以下两个 MAE 输出（用于公平对比）：

1. **训练集 MAE (eval mode)**: 使用 eval 模式预测的训练集 MAE
2. **验证集 MAE (KFold average, original space)**: 使用所有 fold 模型平均的验证集 MAE

这两个 MAE 都是在**原始空间**（经过 Box-Cox 逆变换）计算的，可以公平对比。

## 输出示例

```
训练集 MAE (eval mode): 1234.56
验证集 MAE (KFold average, original space): 1356.78
```

## 注意事项

1. **确保数据路径正确**：检查 `train_path` 和 `test_path` 是否正确
2. **确保有足够的磁盘空间**：模型会保存到 `model_save_dir` 目录
3. **训练时间**：KFold 训练会训练多个模型，需要较长时间
4. **GPU 推荐**：如果有 GPU，确保 `device` 配置为 `"cuda"`

## 完整配置示例

```python
config = {
    "train_path": "/data/luxk/iml_deep_learning_baseline/used_car_train_20200313.csv",
    "test_path": "/data/luxk/iml_deep_learning_baseline/used_car_testB_20200421.csv",
    "output_path": "./submission.csv",
    "num_cols": ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14'],
    "cate_cols": ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'notRepairedDamage'],
    "mlp_config": {
        "embedding_dim": 16,
        "hidden_units": [256, 128, 64, 32],
        "dropout_rates": 0,
        "batch_norm": True,
    },
    "batch_size": 512,
    "epochs": 15,
    "lr": 0.001,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "use_kfold": True,  # 启用 KFold
    "n_folds": 5,
    "early_stopping": {
        "patience": 5,
        "min_delta": 0.0001
    },
    "model_save_dir": "./checkpoints",
    "train_lgb": False,
    "train_cat": False,
}
```

