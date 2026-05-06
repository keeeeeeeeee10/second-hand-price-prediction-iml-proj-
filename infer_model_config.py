"""
从已保存的模型文件中推断 cate_dims 和 num_cols
"""

import torch
import os

def infer_model_config(model_path):
    """
    从模型文件中推断 cate_dims 和 num_cols
    
    Parameters:
    -----------
    model_path : str
        模型文件路径
    
    Returns:
    --------
    cate_dims : dict
        类别特征维度字典
    num_dim : int
        数值特征维度
    """
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model_state = checkpoint['model']
    
    # 从 embedding 层推断 cate_dims
    cate_dims = {}
    for key in model_state.keys():
        if 'emb_layer.embedding_layer' in key and '.weight' in key:
            # 提取特征名称，例如：emb_layer.embedding_layer.model.weight -> model
            parts = key.split('.')
            if len(parts) >= 3:
                feature_name = parts[2]
                # 获取 embedding 的 vocab_size（weight 的第一个维度）
                vocab_size = model_state[key].shape[0]
                cate_dims[feature_name] = vocab_size
    
    # 从 MLP 的第一层推断 num_dim
    # MLP 第一层的输入维度 = num_dim + sum(embedding_dim for each cate feature)
    # embedding_dim 通常是 4
    if 'mlp.dnn.0.weight' in model_state:
        mlp_input_dim = model_state['mlp.dnn.0.weight'].shape[1]
        embedding_dim = 4  # 从配置中获取
        num_embedding_features = len(cate_dims) * embedding_dim
        num_dim = mlp_input_dim - num_embedding_features
    else:
        num_dim = None
    
    return cate_dims, num_dim


if __name__ == '__main__':
    model_path = './checkpoints/model_fold_0.pth'
    if os.path.exists(model_path):
        cate_dims, num_dim = infer_model_config(model_path)
        print("=" * 60)
        print("从模型文件中推断的配置：")
        print("=" * 60)
        print(f"cate_dims: {cate_dims}")
        print(f"num_dim: {num_dim}")
        print("=" * 60)
        
        # 打印格式化的字典，方便复制
        print("\n格式化的 cate_dims（可直接复制到代码中）：")
        print("{")
        for k, v in sorted(cate_dims.items()):
            print(f"    '{k}': {v},")
        print("}")
    else:
        print(f"模型文件不存在: {model_path}")

