# config.py
# 配置与 baseline_deep_learning_data_process.ipynb 保持一致

SEED = 42

# 数值特征列（与 notebook 一致）
NUM_COLS = [
    'power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11',
    'v_12', 'v_13', 'v_14', 'log_power', 'log_kilometer', 'power_per_year', 'km_per_year'
]

# 类别特征列（与 notebook 一致）
CATE_COLS = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'notRepairedDamage']

# MLP 模型配置（与 notebook 一致）
MLP_CONFIG = {
    "embedding_dim": 16,
    "hidden_units": [512, 256, 128, 64],
    "dropout_rates": 0.1,
    "batch_norm": True,
}

# LightGBM 参数（如果需要）
LGB_PARAMS = {
    # 可以在这里添加 LGB 参数
}

# CatBoost 参数（如果需要）
CAT_PARAMS = {
    # 可以在这里添加 CatBoost 参数
}

# 训练配置（与 notebook 一致）
TRAIN_CONFIG = {
    "batch_size": 256,
    "epochs": 40,
    "lr": 0.0007,
    "weight_decay": 1e-5,
    "early_stopping_patience": 7,
    "early_stopping_min_delta": 0.0001,
    "use_scheduler": True,
    "scheduler_patience": 2,
    "scheduler_factor": 0.5,
}
