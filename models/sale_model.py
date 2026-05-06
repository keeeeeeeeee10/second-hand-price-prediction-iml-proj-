"""
SaleModel 类 - 与 notebook 中的 SaleModel 接口完全兼容
这是一个包装类，内部使用 SaleMLP，但提供与 notebook 相同的接口
"""

import torch
import torch.nn as nn
from torch.nn.init import xavier_normal_

# 修复导入：支持直接运行 run_train.py
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.mlp_model import SaleMLP, EmbeddingLayer, MLP


class SaleModel(nn.Module):
    """
    销售价格预测模型（与 notebook 中的 SaleModel 接口完全兼容）
    
    这个类提供与 notebook 中 SaleModel 相同的接口：
    - forward(data) 接收包含所有特征的字典
    - 返回 {'pred': y_pred, 'loss': loss} 字典（如果有 price）
    """
    def __init__(self,
                 is_use_cate_cols=True,
                 vocab_map=None,
                 embedding_dim=16,
                 num_cols=None,
                 cate_cols=None,
                 hidden_units=[256, 128, 64, 32],
                 dropout_rates=0,
                 loss_fun='nn.L1Loss()'):
        """
        Parameters:
        -----------
        is_use_cate_cols : bool
            是否使用类别特征
        vocab_map : dict
            词汇映射字典，格式为 {col_name: {'vocab_size': int}}
        embedding_dim : int
            embedding维度
        num_cols : list
            数值特征列名列表
        cate_cols : list
            类别特征列名列表
        hidden_units : list
            MLP隐藏层单元数列表
        dropout_rates : float or list
            dropout比率
        loss_fun : str
            损失函数字符串，例如 'nn.L1Loss()'
        """
        super(SaleModel, self).__init__()
        self.is_use_cate_cols = is_use_cate_cols
        self.vocab_map = vocab_map
        self.embedding_dim = embedding_dim
        self.num_cols = num_cols
        self.cate_cols = cate_cols
        self.num_nums_fea = len(num_cols) if num_cols else 0
        self.hidden_units = hidden_units
        self.loss_fun = eval(loss_fun)  # self.loss_fun = nn.L1Loss()
        
        # 构建 cate_dims（用于 SaleMLP）
        cate_dims = {}
        if vocab_map:
            for col, vocab_info in vocab_map.items():
                if isinstance(vocab_info, dict) and 'vocab_size' in vocab_info:
                    cate_dims[col] = vocab_info['vocab_size']
        
        # 构建 model_config（用于 SaleMLP）
        model_config = {
            'embedding_dim': embedding_dim,
            'hidden_units': hidden_units,
            'dropout_rates': dropout_rates,
            'batch_norm': True,
            'use_bias': True
        }
        
        # 使用 SaleMLP 作为底层实现
        self.mlp_model = SaleMLP(
            cate_dims=cate_dims,
            num_dim=self.num_nums_fea,
            config=model_config,
            num_cols=num_cols
        )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
        elif isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
    
    def get_dense_input(self, data):
        """
        从 data 字典中提取数值特征
        
        Parameters:
        -----------
        data : dict
            包含所有特征的字典
        
        Returns:
        --------
        torch.Tensor
            数值特征tensor，shape: [batch, num_nums_cols]
        """
        dense_input = []
        for col in self.num_cols:
            if col in data:
                dense_input.append(data[col])
        return torch.stack(dense_input, dim=-1)
    
    def forward(self, data):
        """
        前向传播（与 notebook 中的接口完全一致）
        
        Parameters:
        -----------
        data : dict
            包含所有特征的字典，格式为 {col_name: tensor, 'price': tensor}
        
        Returns:
        --------
        dict
            如果 data 中有 'price'，返回 {'pred': y_pred, 'loss': loss}
            否则返回 {'pred': y_pred}
        """
        # 提取类别特征
        x_cat = {}
        if self.is_use_cate_cols and self.cate_cols:
            for col in self.cate_cols:
                if col in data:
                    x_cat[col] = data[col].long()
        
        # 提取数值特征
        x_num = self.get_dense_input(data)
        
        # 使用 SaleMLP 进行前向传播
        y_pred = self.mlp_model(x_cat if len(x_cat) > 0 else None, x_num)
        
        # 计算损失（如果 data 中有 price）
        if 'price' in data.keys():
            loss = self.loss_fun(y_pred.squeeze(), data['price'])
            output_dict = {'pred': y_pred, 'loss': loss}
        else:
            output_dict = {'pred': y_pred}
        
        return output_dict

