"""
训练函数 - 与 notebook 中的 train_model 和 valid_model 接口完全兼容
这些函数使用 SaleModel 接口（接收 data 字典，返回 output 字典）
"""

import sys
import os
# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils.logger import logger


def train_model(model, train_loader, optimizer, device, metric_list=['mean_absolute_error']):
    """
    训练模型（与 notebook 中的接口完全一致）
    
    Parameters:
    -----------
    model : nn.Module
        模型（应该是 SaleModel 类型，forward 返回 {'pred': ..., 'loss': ...}）
    train_loader : DataLoader
        训练数据加载器
    optimizer : torch.optim.Optimizer
        优化器
    device : torch.device
        设备
    metric_list : list
        指标列表
    
    Returns:
    --------
    dict
        训练指标字典
    """
    model.train()
    pred_list = []
    label_list = []
    max_iter = int(train_loader.dataset.__len__() / train_loader.batch_size)
    
    for idx, data in enumerate(train_loader):
        # 把数据拷贝在指定的device
        for key in data.keys():
            data[key] = data[key].to(device)
        
        # 模型前向+Loss计算
        output = model(data)
        pred = output['pred']
        loss = output['loss']
        
        # 八股文完成模型权重更新
        loss.backward()
        optimizer.step()
        model.zero_grad()

        pred_list.extend(pred.squeeze(-1).cpu().detach().numpy())
        label_list.extend(data['price'].squeeze(-1).cpu().detach().numpy())
        
        if idx % 50 == 0:
            logger.info(f"Iter:{idx}/{max_iter} Loss:{round(loss.item(), 4)}")
    
    res_dict = {}
    for metric in metric_list:
        if metric == 'mean_absolute_error':
            res_dict[metric] = mean_absolute_error(label_list, pred_list)
        elif metric == 'mean_squared_error':
            res_dict[metric] = mean_squared_error(label_list, pred_list)
        else:
            # 尝试使用 eval 动态调用
            try:
                res_dict[metric] = eval(metric)(label_list, pred_list)
            except:
                pass

    return res_dict


def valid_model(model, valid_loader, device, metric_list=['mean_absolute_error']):
    """
    验证模型（与 notebook 中的接口完全一致）
    
    Parameters:
    -----------
    model : nn.Module
        模型（应该是 SaleModel 类型）
    valid_loader : DataLoader
        验证数据加载器
    device : torch.device
        设备
    metric_list : list
        指标列表
    
    Returns:
    --------
    dict
        验证指标字典
    """
    model.eval()
    pred_list = []
    label_list = []

    for data in valid_loader:
        # 把数据拷贝在指定的device
        for key in data.keys():
            data[key] = data[key].to(device)
        
        # 模型前向
        output = model(data)
        pred = output['pred']

        pred_list.extend(pred.squeeze(-1).cpu().detach().numpy())
        label_list.extend(data['price'].squeeze(-1).cpu().detach().numpy())
    
    res_dict = {}
    for metric in metric_list:
        if metric == 'mean_absolute_error':
            res_dict[metric] = mean_absolute_error(label_list, pred_list)
        elif metric == 'mean_squared_error':
            res_dict[metric] = mean_squared_error(label_list, pred_list)
        else:
            # 尝试使用 eval 动态调用
            try:
                res_dict[metric] = eval(metric)(label_list, pred_list)
            except:
                pass

    return res_dict

