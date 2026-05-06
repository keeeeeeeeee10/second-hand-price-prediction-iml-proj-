"""
PyTorch MLP 模型定义
只负责定义网络结构，不涉及训练逻辑
"""

import torch
import torch.nn as nn
from torch.nn.init import xavier_normal_


class EmbeddingLayer(nn.Module):
    """
    Embedding层：用于对离散特征进行编码映射
    """
    def __init__(self, vocab_map=None, embedding_dim=None):
        super(EmbeddingLayer, self).__init__()
        self.vocab_map = vocab_map
        self.embedding_dim = embedding_dim
        self.embedding_layer = nn.ModuleDict()
        self.emb_feature = []
        
        # 使用字典来存储每个离散特征的Embedding
        if vocab_map is not None:
            for col in self.vocab_map.keys():
                self.emb_feature.append(col)
                self.embedding_layer.update({col: nn.Embedding(
                    self.vocab_map[col]['vocab_size'],
                    self.embedding_dim,
                )})

    def forward(self, x_cat):
        """
        对所有的sparse特征挨个进行embedding
        
        Parameters:
        -----------
        x_cat : dict
            类别特征字典，格式为 {col_name: tensor}
        
        Returns:
        --------
        torch.Tensor
            拼接后的embedding特征，shape: [batch, num_cate_cols, embedding_dim]
        """
        feature_emb_list = []
        for col in self.emb_feature:
            inp = x_cat[col].long().view(-1, 1)
            feature_emb_list.append(self.embedding_layer[col](inp))
        return torch.cat(feature_emb_list, dim=1)


class MLP(nn.Module):
    """
    多层感知机（MLP）模块
    """
    def __init__(self,
                 input_dim,
                 output_dim=None,
                 hidden_units=[],
                 hidden_activations="ReLU",
                 final_activation=None,
                 dropout_rates=0,
                 batch_norm=False,
                 use_bias=True):
        super(MLP, self).__init__()
        dense_layers = []
        
        if not isinstance(dropout_rates, list):
            dropout_rates = [dropout_rates] * len(hidden_units)
        if not isinstance(hidden_activations, list):
            hidden_activations = [hidden_activations] * len(hidden_units)
        
        hidden_activations = [self.set_activation(x) for x in hidden_activations]
        hidden_units = [input_dim] + hidden_units
        
        for idx in range(len(hidden_units) - 1):
            dense_layers.append(nn.Linear(hidden_units[idx], hidden_units[idx + 1], bias=use_bias))
            if batch_norm:
                dense_layers.append(nn.BatchNorm1d(hidden_units[idx + 1]))
            if hidden_activations[idx]:
                dense_layers.append(hidden_activations[idx])
            if dropout_rates[idx] > 0:
                dense_layers.append(nn.Dropout(p=dropout_rates[idx]))
        
        if output_dim is not None:
            dense_layers.append(nn.Linear(hidden_units[-1], output_dim, bias=use_bias))
        if final_activation is not None:
            dense_layers.append(self.set_activation(final_activation))
        
        self.dnn = nn.Sequential(*dense_layers)
    
    def set_activation(self, activation):
        """
        设置激活函数，使用 duck typing 检查字符串，避免 str 类型被覆盖的问题
        """
        # 检查对象是否有 lower 方法（字符串的特征）
        if hasattr(activation, 'lower') and callable(getattr(activation, 'lower', None)):
            if activation.lower() == "relu":
                return nn.ReLU()
            elif activation.lower() == "gelu":
                return nn.GELU()
            elif activation.lower() == "sigmoid":
                return nn.Sigmoid()
            elif activation.lower() == "tanh":
                return nn.Tanh()
            else:
                return getattr(nn, activation)()
        else:
            return activation

    def forward(self, inputs):
        return self.dnn(inputs)


class ResidualBlock(nn.Module):
    """
    Residual block with optional LayerNorm and GELU.
    """
    def __init__(self, in_dim, out_dim, activation="GELU", dropout=0.0, use_layer_norm=True, use_bias=True):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim, bias=use_bias)
        self.ln = nn.LayerNorm(out_dim) if use_layer_norm else None
        self.act = self.set_activation(activation)
        self.drop = nn.Dropout(p=dropout) if dropout and dropout > 0 else None
        self.proj = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else None
    
    def set_activation(self, activation):
        if hasattr(activation, 'lower') and callable(getattr(activation, 'lower', None)):
            if activation.lower() == "relu":
                return nn.ReLU()
            elif activation.lower() == "gelu":
                return nn.GELU()
            elif activation.lower() == "sigmoid":
                return nn.Sigmoid()
            elif activation.lower() == "tanh":
                return nn.Tanh()
            else:
                return getattr(nn, activation)()
        else:
            return activation
    
    def forward(self, x):
        out = self.fc(x)
        if self.ln is not None:
            out = self.ln(out)
        if self.act is not None:
            out = self.act(out)
        if self.drop is not None:
            out = self.drop(out)
        res = self.proj(x) if self.proj is not None else x
        return out + res


class ResidualMLP(nn.Module):
    """
    Residual MLP with LayerNorm + GELU blocks.
    """
    def __init__(self,
                 input_dim,
                 output_dim=1,
                 hidden_units=None,
                 activation="GELU",
                 dropout_rates=0,
                 use_layer_norm=True,
                 use_bias=True):
        super().__init__()
        hidden_units = hidden_units or []
        if not isinstance(dropout_rates, list):
            dropout_rates = [dropout_rates] * len(hidden_units)
        
        self.blocks = nn.ModuleList()
        in_dim = input_dim
        for idx, out_dim in enumerate(hidden_units):
            drop = dropout_rates[idx] if idx < len(dropout_rates) else 0
            self.blocks.append(
                ResidualBlock(
                    in_dim, out_dim,
                    activation=activation,
                    dropout=drop,
                    use_layer_norm=use_layer_norm,
                    use_bias=use_bias
                )
            )
            in_dim = out_dim
        
        self.head = nn.Linear(in_dim, output_dim, bias=use_bias)
    
    def forward(self, inputs):
        x = inputs
        for block in self.blocks:
            x = block(x)
        return self.head(x)


class SaleMLP(nn.Module):
    """
    销售价格预测 MLP 模型
    只负责定义网络结构，不涉及训练逻辑
    """
    def __init__(self, cate_dims, num_dim, config, num_cols=None):
        """
        Parameters:
        -----------
        cate_dims : dict
            类别特征的维度字典，格式为 {col_name: vocab_size}
            例如：{'model': 100, 'brand': 50, ...}
        num_dim : int
            数值特征的维度（数量）
        config : dict
            模型配置字典，包含：
            - embedding_dim: int, embedding维度
            - hidden_units: list, MLP隐藏层单元数列表
            - dropout_rates: float or list, dropout比率
            - batch_norm: bool, 是否使用BatchNorm
            - use_bias: bool, 是否使用bias
        num_cols : list, optional
            数值特征列名列表（用于从数据中提取特征）
        """
        super(SaleMLP, self).__init__()
        
        self.cate_dims = cate_dims
        self.num_dim = num_dim
        self.num_cols = num_cols if num_cols is not None else []
        self.config = config
        
        # 获取配置参数
        embedding_dim = config.get('embedding_dim', 16)
        hidden_units = config.get('hidden_units', [256, 128, 64, 32])
        dropout_rates = config.get('dropout_rates', 0)
        batch_norm = config.get('batch_norm', True)
        use_bias = config.get('use_bias', True)
        mlp_type = config.get('mlp_type', 'standard')
        activation = config.get('activation', 'ReLU')
        use_layer_norm = config.get('use_layer_norm', True)
        embedding_dropout = config.get('embedding_dropout', 0.0)
        
        # 构建 vocab_map（用于 EmbeddingLayer）
        vocab_map = {}
        for col, vocab_size in cate_dims.items():
            vocab_map[col] = {'vocab_size': vocab_size}
        
        # 类别特征embedding层
        if len(cate_dims) > 0:
            self.emb_layer = EmbeddingLayer(
                vocab_map=vocab_map,
                embedding_dim=embedding_dim
            )
            # 类别特征embedding后的维度
            cate_emb_dim = embedding_dim * len(cate_dims)
        else:
            self.emb_layer = None
            cate_emb_dim = 0
        
        self.emb_dropout = nn.Dropout(p=embedding_dropout) if embedding_dropout and embedding_dropout > 0 else None
        
        # MLP输入维度 = 数值特征维度 + 类别特征embedding维度
        mlp_input_dim = num_dim + cate_emb_dim
        
        # MLP层
        if str(mlp_type).lower() in ["residual", "res", "res_mlp"]:
            self.mlp = ResidualMLP(
                input_dim=mlp_input_dim,
                output_dim=1,
                hidden_units=hidden_units,
                activation=activation,
                dropout_rates=dropout_rates,
                use_layer_norm=use_layer_norm,
                use_bias=use_bias
            )
        else:
            self.mlp = MLP(
                input_dim=mlp_input_dim,
                output_dim=1,
                hidden_units=hidden_units,
                hidden_activations=activation,
                final_activation=None,
                dropout_rates=dropout_rates,
                batch_norm=batch_norm,
                use_bias=use_bias
            )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
        elif isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
    
    def forward(self, x_cat, x_num):
        """
        前向传播
        
        Parameters:
        -----------
        x_cat : dict or None
            类别特征字典，格式为 {col_name: tensor}
            每个tensor的shape: [batch_size]
            如果为None，表示不使用类别特征
        x_num : torch.Tensor
            数值特征tensor，shape: [batch_size, num_dim]
        
        Returns:
        --------
        torch.Tensor
            预测结果，shape: [batch_size, 1]
        """
        # 处理类别特征
        if x_cat is not None and self.emb_layer is not None:
            # 类别特征embedding: [batch, num_cate_cols, embedding_dim]
            sparse_fea = self.emb_layer(x_cat)
            # 展平: [batch, num_cate_cols * embedding_dim]
            sparse_fea = torch.flatten(sparse_fea, start_dim=1)
            if self.emb_dropout is not None:
                sparse_fea = self.emb_dropout(sparse_fea)
            # 拼接类别特征和数值特征: [batch, num_dim + num_cate_cols * embedding_dim]
            if x_num is not None:
                mlp_input = torch.cat([sparse_fea, x_num], dim=-1)
            else:
                mlp_input = sparse_fea
        else:
            # 只使用数值特征
            mlp_input = x_num
        
        if mlp_input is None:
            raise ValueError("No input features available for MLP.")
        
        # MLP前向传播
        y_pred = self.mlp(mlp_input)
        
        return y_pred
