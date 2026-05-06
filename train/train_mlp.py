"""
MLP 模型训练逻辑
包含: Dataset、训练/验证函数、KFold交叉验证、Early Stopping
"""

import os
import shutil
import random
import torch
import torch.nn as nn
import torch.utils.data as D
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
import copy

try:
    from torch.optim.swa_utils import AveragedModel, update_bn
except Exception:
    AveragedModel = None
    update_bn = None

# 修复导入：使用绝对导入以支持直接运行 run_train.py
import sys
import os
# 添加父目录到路径，以便导入 mlp_train 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.mlp_model import SaleMLP
from utils.logger import logger


def set_seed(seed, deterministic=False):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()

    def apply_shadow(self, model):
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


class SaleDataset(Dataset):
    """
    销售数据Dataset
    """
    def __init__(self, df, cate_cols, num_cols):
        self.df = df
        self.cate_cols = cate_cols
        self.num_cols = num_cols
        self.feature_name = cate_cols + num_cols
            
    def __getitem__(self, index):
        # notebook 中的实现：返回包含所有特征的字典
        data = dict()
        for col in self.feature_name:
            if col in self.df.columns:
                data[col] = torch.Tensor([self.df[col].iloc[index]]).squeeze(-1)
        if 'price' in self.df.columns:
            data['price'] = torch.Tensor([self.df['price'].iloc[index]]).squeeze(-1)
        return data

    def __len__(self):
        return len(self.df)


def get_dataloader(df, cate_cols, num_cols, batch_size=256, num_workers=2, shuffle=True):
    """
    创建DataLoader
    
    Parameters:
    -----------
    df : pd.DataFrame
        数据框
    cate_cols : list
        类别特征列名列表
    num_cols : list
        数值特征列名列表
    batch_size : int
        批次大小
    num_workers : int
        数据加载线程数
    shuffle : bool
        是否打乱数据
    
    Returns:
    --------
    DataLoader
    """
    dataset = SaleDataset(df, cate_cols, num_cols)
    dataloader = D.DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers
    )
    return dataloader


def train_epoch(model, train_loader, optimizer, criterion, device, log_interval=50, ema=None):
    """
    训练一个epoch
    
    Parameters:
    -----------
    model : nn.Module
        模型
    train_loader : DataLoader
        训练数据加载器
    optimizer : torch.optim.Optimizer
        优化器
    criterion : nn.Module
        损失函数
    device : torch.device
        设备
    log_interval : int
        日志打印间隔
    
    Returns:
    --------
    dict
        训练指标字典
    """
    model.train()
    pred_list = []
    label_list = []
    total_loss = 0.0
    num_batches = 0
    
    max_iter = len(train_loader)
    
    for idx, data in enumerate(train_loader):
        # 将数据移到设备（notebook 中的实现）
        for key in data.keys():
            data[key] = data[key].to(device)
        
        labels = data['price'] if 'price' in data else None
        
        # 前向传播（需要适配 notebook 的接口）
        # 提取类别特征和数值特征
        x_cat = {}
        for col in model.cate_dims.keys():
            if col in data:
                x_cat[col] = data[col].long()
        
        x_num_list = []
        for col in model.num_cols:
            if col in data:
                x_num_list.append(data[col])
        x_num = torch.stack(x_num_list, dim=-1) if len(x_num_list) > 0 else None
        
        y_pred = model(x_cat if len(x_cat) > 0 else None, x_num)
        y_pred = y_pred.squeeze(-1)
        
        # 计算损失
        loss = criterion(y_pred, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if ema is not None:
            ema.update(model)
        
        # 记录预测和标签（用于计算指标）
        if labels is not None:
            pred_list.extend(y_pred.detach().cpu().numpy())
            label_list.extend(labels.detach().cpu().numpy())
        
        total_loss += loss.item()
        num_batches += 1
        
        # 打印日志
        if (idx + 1) % log_interval == 0:
            logger.info(f"Iter: {idx+1}/{max_iter} Loss: {round(loss.item(), 4)}")
    
    # 计算指标
    metrics = {}
    if len(pred_list) > 0:
        metrics['mean_absolute_error'] = mean_absolute_error(label_list, pred_list)
        metrics['mean_squared_error'] = mean_squared_error(label_list, pred_list)
        metrics['loss'] = total_loss / num_batches
    
    return metrics


def valid_epoch(model, valid_loader, criterion, device):
    """
    验证一个epoch
    
    Parameters:
    -----------
    model : nn.Module
        模型
    valid_loader : DataLoader
        验证数据加载器
    criterion : nn.Module
        损失函数
    device : torch.device
        设备
    
    Returns:
    --------
    dict
        验证指标字典
    """
    model.eval()
    pred_list = []
    label_list = []
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for data in valid_loader:
            # 将数据移到设备（notebook 中的实现）
            for key in data.keys():
                data[key] = data[key].to(device)
            
            labels = data['price'] if 'price' in data else None
            
            # 前向传播（需要适配 notebook 的接口）
            # 提取类别特征和数值特征
            x_cat = {}
            for col in model.cate_dims.keys():
                if col in data:
                    x_cat[col] = data[col].long()
            
            x_num_list = []
            for col in model.num_cols:
                if col in data:
                    x_num_list.append(data[col])
            x_num = torch.stack(x_num_list, dim=-1) if len(x_num_list) > 0 else None
            
            y_pred = model(x_cat if len(x_cat) > 0 else None, x_num)
            y_pred = y_pred.squeeze(-1)
            
            # 计算损失
            if labels is not None:
                loss = criterion(y_pred, labels)
                total_loss += loss.item()
                num_batches += 1
                
                pred_list.extend(y_pred.cpu().numpy())
                label_list.extend(labels.cpu().numpy())
    
    # 计算指标
    metrics = {}
    if len(pred_list) > 0:
        metrics['mean_absolute_error'] = mean_absolute_error(label_list, pred_list)
        metrics['mean_squared_error'] = mean_squared_error(label_list, pred_list)
        if num_batches > 0:
            metrics['loss'] = total_loss / num_batches
    
    return metrics


def eval_train_model(model, train_df, cate_cols, num_cols, device, batch_size=256, metric_list=['mean_absolute_error']):
    """
    在 eval 模式下评估训练集性能（用于与验证集 MAE 公平比较）
    这个方法使用 model.eval() 和 torch.no_grad()，确保 dropout、batch norm 等处于推理模式
    
    注意：使用单进程 DataLoader (num_workers=0) 避免多进程死锁问题
    
    Parameters:
    -----------
    model : nn.Module
        模型
    train_df : pd.DataFrame
        训练数据框（用于创建新的单进程 DataLoader，避免多进程死锁）
    cate_cols : list
        类别特征列名列表
    num_cols : list
        数值特征列名列表
    device : torch.device
        设备
    batch_size : int
        批次大小
    metric_list : list
        指标列表
    
    Returns:
    --------
    dict
        评估指标字典
    """
    model.eval()
    pred_list = []
    label_list = []

    # 创建单进程 DataLoader 避免死锁（num_workers=0）
    eval_train_loader = get_dataloader(
        train_df, cate_cols, num_cols,
        batch_size=batch_size, num_workers=0, shuffle=False
    )

    with torch.no_grad():
        for data in eval_train_loader:
            # 把数据拷贝在指定的device
            for key in data.keys():
                data[key] = data[key].to(device)
            
            # 提取类别特征和数值特征
            x_cat = {}
            for col in model.cate_dims.keys():
                if col in data:
                    x_cat[col] = data[col].long()
            
            x_num_list = []
            for col in model.num_cols:
                if col in data:
                    x_num_list.append(data[col])
            x_num = torch.stack(x_num_list, dim=-1) if len(x_num_list) > 0 else None
            
            # 模型前向（eval 模式，无梯度计算）
            y_pred = model(x_cat if len(x_cat) > 0 else None, x_num)
            y_pred = y_pred.squeeze(-1)

            pred_list.extend(y_pred.cpu().numpy())
            label_list.extend(data['price'].cpu().numpy())
    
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


def test_model(model, test_loader, device):
    """
    对测试集进行预测
    
    Parameters:
    -----------
    model : nn.Module
        模型
    test_loader : DataLoader
        测试数据加载器
    device : torch.device
        设备
    
    Returns:
    --------
    np.ndarray
        预测结果数组
    """
    model.eval()
    pred_list = []

    with torch.no_grad():
        for data in test_loader:
            # 把数据拷贝在指定的device
            for key in data.keys():
                data[key] = data[key].to(device)
            
            # 提取类别特征和数值特征
            x_cat = {}
            for col in model.cate_dims.keys():
                if col in data:
                    x_cat[col] = data[col].long()
            
            x_num_list = []
            for col in model.num_cols:
                if col in data:
                    x_num_list.append(data[col])
            x_num = torch.stack(x_num_list, dim=-1) if len(x_num_list) > 0 else None
            
            # 模型前向
            y_pred = model(x_cat if len(x_cat) > 0 else None, x_num)
            pred_list.extend(y_pred.squeeze().cpu().numpy())

    return np.array(pred_list)


class EarlyStopping:
    """
    Early Stopping 机制
    """
    def __init__(self, patience=10, min_delta=0.0, mode='min'):
        """
        Parameters:
        -----------
        patience : int
            容忍多少个epoch没有改善
        min_delta : float
            最小改善幅度
        mode : str
            'min' 表示指标越小越好，'max' 表示指标越大越好
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        """
        检查是否应该early stop
        
        Parameters:
        -----------
        score : float
            当前指标值
        
        Returns:
        --------
        bool
            是否应该early stop
        """
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'min':
            if score < self.best_score - self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        else:  # mode == 'max'
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        
        if self.counter >= self.patience:
            self.early_stop = True
        
        return self.early_stop


def train_mlp(train_df, val_df, config, test_df=None, test_loader=None):
    """
    训练MLP模型
    
    Parameters:
    -----------
    train_df : pd.DataFrame
        训练数据框，必须包含所有特征列和'price'列
    val_df : pd.DataFrame
        验证数据框，必须包含所有特征列和'price'列
    config : dict
        配置字典，包含：
        - cate_cols: list, 类别特征列名列表
        - num_cols: list, 数值特征列名列表
        - cate_dims: dict, 类别特征维度字典 {col_name: vocab_size}
        - model_config: dict, 模型配置（embedding_dim, hidden_units等）
        - batch_size: int, 批次大小
        - epochs: int, 训练轮数
        - lr: float, 学习率
        - device: str, 设备 ('cuda' or 'cpu')
        - use_kfold: bool, 是否使用KFold交叉验证（默认False）
        - n_folds: int, KFold折数（当use_kfold=True时使用）
        - early_stopping: dict, Early stopping配置（patience, min_delta）
        - model_save_dir: str, 模型保存目录（可选）
    test_df : pd.DataFrame, optional
        测试数据框（用于 KFold 模式下的测试集预测）
    test_loader : DataLoader, optional
        测试数据加载器（用于 KFold 模式下的测试集预测）
    
    Returns:
    --------
    best_model : nn.Module
        最佳模型
    val_mae : float
        验证集MAE
    oof_pre : np.ndarray, optional
        Out-of-fold 预测（仅当 use_kfold=True 时返回）
    train_pre_eval : np.ndarray, optional
        训练集 eval 模式预测（仅当 use_kfold=True 时返回）
    y_pre : np.ndarray, optional
        测试集预测（仅当 use_kfold=True 且 test_df/test_loader 提供时返回）
    """
    # 解析配置
    cate_cols = config['cate_cols']
    num_cols = config['num_cols']
    cate_dims = config['cate_dims']
    model_config = config.get('model_config', {})
    batch_size = config.get('batch_size', 512)
    epochs = config.get('epochs', 15)
    lr = config.get('lr', 0.001)
    device_str = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    use_kfold = config.get('use_kfold', False)
    n_folds = config.get('n_folds', 5)
    early_stopping_config = config.get('early_stopping', None)
    model_save_dir = config.get('model_save_dir', None)
    seed = config.get('seed', None)
    deterministic = config.get('deterministic', False)
    use_ema = config.get('use_ema', False)
    ema_decay = float(config.get('ema_decay', 0.999))
    use_swa = config.get('use_swa', False)
    swa_start = config.get('swa_start', None)
    swa_update_bn = config.get('swa_update_bn', False)

    if use_ema and use_swa:
        raise ValueError("use_ema and use_swa cannot both be True")

    if use_swa and AveragedModel is None:
        logger.warning("SWA requested but torch.optim.swa_utils is unavailable; disabling SWA")
        use_swa = False

    set_seed(seed, deterministic=deterministic)
    
    device = torch.device(device_str)
    logger.info(f"Using device: {device}")
    
    # 损失函数：对离群点更稳健
    criterion = nn.SmoothL1Loss(beta=1.0)
    
    # 是否使用KFold
    if use_kfold:
        logger.info(f"Using KFold cross-validation with {n_folds} folds")
        kfold_seed = config.get('kfold_seed', seed if seed is not None else 42)
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=kfold_seed)
        
        # 合并train_df和val_df进行KFold
        full_df = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)
        fold_val_maes = []
        fold_models = []
        fold_oof_maes_ori = []  # 存储每个 fold 的 OOF MAE（原始空间）
        
        # 初始化预测数组（notebook 中的逻辑）
        oof_pre = np.zeros(len(full_df))
        train_pre_eval = np.zeros(len(full_df))
        y_pre = None
        if test_df is not None:
            y_pre = np.zeros(len(test_df))
        elif test_loader is not None:
            # 如果提供了 test_loader，尝试从 dataset 获取长度
            try:
                test_dataset_size = len(test_loader.dataset)
                y_pre = np.zeros(test_dataset_size)
            except:
                y_pre = None
        
        # 获取 Box-Cox 参数（用于后续计算原始空间的 MAE）
        boxcox_lambda = config.get('boxcox_lambda', None)
        boxcox_shift = config.get('boxcox_shift', 1)
        
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(full_df)):
            logger.info(f"Fold {fold_idx + 1}/{n_folds}")
            fold_train_df = full_df.iloc[train_idx].reset_index(drop=True)
            fold_val_df = full_df.iloc[val_idx].reset_index(drop=True)
            
            # 创建数据加载器（notebook 中使用 num_workers=4 用于训练，num_workers=0 用于验证）
            train_loader = get_dataloader(
                fold_train_df, cate_cols, num_cols, 
                batch_size=batch_size, num_workers=4, shuffle=True
            )
            val_loader = get_dataloader(
                fold_val_df, cate_cols, num_cols, 
                batch_size=batch_size, num_workers=0, shuffle=False
            )
            
            # 创建模型
            model = SaleMLP(cate_dims=cate_dims, num_dim=len(num_cols), config=model_config, num_cols=num_cols)
            model = model.to(device)
            ema = EMA(model, decay=ema_decay) if use_ema else None
            swa_model = AveragedModel(model).to(device) if use_swa else None
            swa_n = 0
            if use_swa:
                if swa_start is None:
                    swa_start_epoch = max(0, int(epochs * 0.75))
                else:
                    swa_start_epoch = max(0, int(swa_start))
            else:
                swa_start_epoch = None
            
            # 优化器（notebook 中的逻辑）
            weight_decay = float(config.get('weight_decay', 0))
            optimizer = torch.optim.Adam(
                model.parameters(), 
                lr=lr, 
                betas=(0.9, 0.999), 
                eps=1e-08, 
                weight_decay=weight_decay
            )
            
            # 添加学习率调度器（notebook 中的逻辑）
            scheduler = None
            if config.get('use_scheduler', False):
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', 
                    factor=config.get('scheduler_factor', 0.5),
                    patience=config.get('scheduler_patience', 3)
                )
            
            # 早停机制（notebook 中的逻辑）
            best_val_mae = float('inf')
            patience_counter = 0
            best_model_state = None
            model_loaded = False  # 标志：是否已经加载了最佳模型
            early_stopping_patience = config.get('early_stopping_patience', 5)
            early_stopping_min_delta = config.get('early_stopping_min_delta', 0.0001)
            
            # 训练循环
            for epoch in range(epochs):
                logger.info(f"Start Training Epoch: {epoch + 1}")
                
                # 训练
                train_metrics = train_epoch(model, train_loader, optimizer, criterion, device, ema=ema)
                logger.info(f"Train Metric (training mode): {train_metrics}")

                if use_swa and epoch >= swa_start_epoch:
                    swa_model.update_parameters(model)
                    swa_n += 1
                
                # 在 eval 模式下评估训练集（用于与验证集公平比较）- notebook 中的逻辑
                # 使用 DataFrame 创建单进程 DataLoader，避免多进程死锁
                if use_ema:
                    ema.apply_shadow(model)
                train_metric_eval = eval_train_model(model, fold_train_df, cate_cols, num_cols, device, batch_size=batch_size)
                logger.info(f"Train Metric (eval mode): {train_metric_eval}")
                
                # 验证
                val_metrics = valid_epoch(model, val_loader, criterion, device)
                logger.info(f"Valid Metric: {val_metrics}")
                if use_ema:
                    ema.restore(model)
                
                val_mae = val_metrics.get('mean_absolute_error', float('inf'))
                
                # 学习率调度（notebook 中的逻辑）
                if scheduler is not None:
                    scheduler.step(val_mae)
                    current_lr = optimizer.param_groups[0]['lr']
                    logger.info(f"Current Learning Rate: {current_lr}")
                
                # 早停检查（notebook 中的逻辑）
                current_valid_mae = val_mae
                if current_valid_mae < best_val_mae - early_stopping_min_delta:
                    best_val_mae = current_valid_mae
                    patience_counter = 0
                    # 保存最佳模型
                    if use_ema:
                        ema.apply_shadow(model)
                        best_model_state = copy.deepcopy(model.state_dict())
                        ema.restore(model)
                    else:
                        best_model_state = copy.deepcopy(model.state_dict())
                    logger.info(f"Best Valid MAE improved to: {best_val_mae:.6f}")
                else:
                    patience_counter += 1
                    logger.info(f"No improvement. Patience: {patience_counter}/{early_stopping_patience}")
                
                # 早停
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    # 加载最佳模型
                    if best_model_state is not None:
                        model.load_state_dict(best_model_state)
                        model_loaded = True
                    break
            
            # 加载最佳模型（如果训练完成但还没有加载）
            if use_swa and swa_n > 0:
                if swa_update_bn and update_bn is not None:
                    update_bn(train_loader, swa_model)
                best_model_state = copy.deepcopy(swa_model.module.state_dict())
                model_loaded = False
            elif use_swa and swa_n == 0:
                logger.warning("SWA enabled but no SWA updates were applied; using best base model")

            if best_model_state is not None and not model_loaded:
                model.load_state_dict(best_model_state)
            
            fold_val_maes.append(best_val_mae)
            fold_models.append(model)
            
            # 保存模型（如果指定了保存目录）
            if model_save_dir:
                os.makedirs(model_save_dir, exist_ok=True)
                model_path = os.path.join(model_save_dir, f'model_fold_{fold_idx}.pth')
                # 将模型移到 CPU 再保存，避免 GPU 内存问题
                model_state = model.state_dict()
                # 确保所有张量都在 CPU 上
                cpu_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v 
                            for k, v in model_state.items()}
                # 先保存到临时文件，再移动，确保原子性
                temp_path = model_path + '.tmp'
                try:
                    torch.save({'model': cpu_state}, temp_path)
                    # 原子性移动
                    shutil.move(temp_path, model_path)
                    logger.info(f"Model saved to {model_path}")
                except Exception as e:
                    logger.error(f"Failed to save model to {model_path}: {e}")
                    # 清理临时文件
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    raise
            
            # oof推理（验证集的预测）- notebook 中的逻辑
            oof_pre[val_idx] = test_model(model, val_loader, device=device)
            
            # 计算当前 fold 的 OOF MAE（原始空间）
            if boxcox_lambda is not None:
                from scipy.special import inv_boxcox
                # 获取验证集的真实值和预测值（Box-Cox 空间）
                val_y_true_boxcox = full_df.iloc[val_idx]['price'].values
                val_pred_boxcox = oof_pre[val_idx]
                
                # 反变换到原始空间
                val_y_true_ori = inv_boxcox(val_y_true_boxcox, boxcox_lambda) - boxcox_shift
                val_pred_ori = inv_boxcox(val_pred_boxcox, boxcox_lambda) - boxcox_shift
                
                # 计算 OOF MAE（原始空间）
                fold_oof_mae_ori = mean_absolute_error(val_y_true_ori, val_pred_ori)
                fold_oof_maes_ori.append(fold_oof_mae_ori)
                logger.info(f"Fold {fold_idx + 1} OOF MAE (original space): {fold_oof_mae_ori:.4f}")
            else:
                # 如果没有 Box-Cox 变换，直接使用 Box-Cox 空间的 MAE
                val_y_true_boxcox = full_df.iloc[val_idx]['price'].values
                val_pred_boxcox = oof_pre[val_idx]
                fold_oof_mae_ori = mean_absolute_error(val_y_true_boxcox, val_pred_boxcox)
                fold_oof_maes_ori.append(fold_oof_mae_ori)
                logger.info(f"Fold {fold_idx + 1} OOF MAE (no Box-Cox transform): {fold_oof_mae_ori:.4f}")
            
            # 对训练集进行 eval 模式预测（用于与验证集公平比较）- notebook 中的逻辑
            # 注意：notebook 中使用的是整个 train_df，而不是 full_df
            # 但我们的 full_df 就是合并后的训练+验证集，所以应该使用 full_df
            train_loader_full = get_dataloader(
                full_df, cate_cols, num_cols,
                batch_size=batch_size, num_workers=0, shuffle=False
            )
            train_pre_fold = test_model(model, train_loader_full, device=device)
            train_pre_eval += train_pre_fold / n_folds
            
            # 测试集推理 - notebook 中的逻辑
            if test_loader is not None:
                test_pred_fold = test_model(model, test_loader, device=device)
                y_pre += np.array(test_pred_fold) / n_folds
            elif test_df is not None:
                test_loader_fold = get_dataloader(
                    test_df, cate_cols, num_cols,
                    batch_size=batch_size, num_workers=0, shuffle=False
                )
                test_pred_fold = test_model(model, test_loader_fold, device=device)
                y_pre += np.array(test_pred_fold) / n_folds
        
        # 选择最佳模型（验证集MAE最小的）
        best_fold_idx = np.argmin(fold_val_maes)
        best_model = fold_models[best_fold_idx]
        val_mae = fold_val_maes[best_fold_idx]
        
        logger.info(f"Best fold: {best_fold_idx + 1}, Val MAE: {val_mae:.4f}")
        logger.info(f"All fold Val MAEs: {fold_val_maes}")
        
        # ========== 计算并输出每个 fold 的 OOF MAE（原始空间）==========
        if len(fold_oof_maes_ori) > 0:
            # 计算汇总统计
            fold_oof_maes_ori_array = np.array(fold_oof_maes_ori)
            mlp_mae_mean = np.mean(fold_oof_maes_ori_array)
            mlp_mae_std = np.std(fold_oof_maes_ori_array, ddof=1)  # 样本标准差
            
            # 输出每个 fold 的 OOF MAE（原始空间）
            logger.info("=" * 60)
            logger.info("OOF MAE Results (Original Space)")
            logger.info("=" * 60)
            logger.info("Fold-wise OOF MAE:")
            for fold_idx, mae in enumerate(fold_oof_maes_ori):
                logger.info(f"  Fold {fold_idx + 1}: {mae:.4f}")
            logger.info("-" * 60)
            logger.info(f"Mean OOF MAE: {mlp_mae_mean:.4f}")
            logger.info(f"Std OOF MAE:  {mlp_mae_std:.4f}")
            logger.info(f"OOF MAE (mean±std): {mlp_mae_mean:.4f} ± {mlp_mae_std:.4f}")
            logger.info("=" * 60)
            
            # 保存结果到文件
            model_save_dir = config.get('model_save_dir', None)
            if model_save_dir:
                output_file = os.path.join(model_save_dir, 'OOF_MAE_results.txt')
                with open(output_file, 'w') as f:
                    f.write("OOF MAE Results (Original Space)\n")
                    f.write("=" * 60 + "\n")
                    f.write("Fold-wise OOF MAE:\n")
                    for fold_idx, mae in enumerate(fold_oof_maes_ori):
                        f.write(f"  Fold {fold_idx + 1}: {mae:.4f}\n")
                    f.write("-" * 60 + "\n")
                    f.write(f"Mean OOF MAE: {mlp_mae_mean:.4f}\n")
                    f.write(f"Std OOF MAE:  {mlp_mae_std:.4f}\n")
                    f.write(f"OOF MAE (mean±std): {mlp_mae_mean:.4f} ± {mlp_mae_std:.4f}\n")
                    f.write("=" * 60 + "\n")
                logger.info(f"OOF MAE results saved to {output_file}")
        
        # 返回 KFold 相关的预测结果
        return best_model, val_mae, oof_pre, train_pre_eval, y_pre
        
    else:
        # 不使用KFold，直接训练
        logger.info("Training without KFold")
        
        # 创建数据加载器（notebook 中使用 num_workers=4 用于训练，num_workers=0 用于验证）
        train_loader = get_dataloader(
            train_df, cate_cols, num_cols, 
            batch_size=batch_size, num_workers=4, shuffle=True
        )
        val_loader = get_dataloader(
            val_df, cate_cols, num_cols, 
            batch_size=batch_size, num_workers=0, shuffle=False
        )
        
        # 创建模型
        model = SaleMLP(cate_dims=cate_dims, num_dim=len(num_cols), config=model_config, num_cols=num_cols)
        model = model.to(device)
        ema = EMA(model, decay=ema_decay) if use_ema else None
        swa_model = AveragedModel(model).to(device) if use_swa else None
        swa_n = 0
        if use_swa:
            if swa_start is None:
                swa_start_epoch = max(0, int(epochs * 0.75))
            else:
                swa_start_epoch = max(0, int(swa_start))
        else:
            swa_start_epoch = None
        
        # 优化器（notebook 中的逻辑）
        weight_decay = float(config.get('weight_decay', 0))
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=lr, 
            betas=(0.9, 0.999), 
            eps=1e-08, 
            weight_decay=weight_decay
        )
        
        # 添加学习率调度器（notebook 中的逻辑）
        scheduler = None
        if config.get('use_scheduler', False):
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', 
                factor=config.get('scheduler_factor', 0.5),
                patience=config.get('scheduler_patience', 3)
            )
        
        # 早停机制（notebook 中的逻辑）
        best_val_mae = float('inf')
        patience_counter = 0
        best_model_state = None
        model_loaded = False  # 标志：是否已经加载了最佳模型
        early_stopping_patience = config.get('early_stopping_patience', 5)
        early_stopping_min_delta = config.get('early_stopping_min_delta', 0.0001)
        
        # 训练循环
        for epoch in range(epochs):
            logger.info(f"Start Training Epoch: {epoch + 1}")
            
            # 训练
            train_metrics = train_epoch(model, train_loader, optimizer, criterion, device, ema=ema)
            logger.info(f"Train Metric (training mode): {train_metrics}")

            if use_swa and epoch >= swa_start_epoch:
                swa_model.update_parameters(model)
                swa_n += 1
            
            # 在 eval 模式下评估训练集（用于与验证集公平比较）- notebook 中的逻辑
            # 使用 DataFrame 创建单进程 DataLoader，避免多进程死锁
            if use_ema:
                ema.apply_shadow(model)
            train_metric_eval = eval_train_model(model, train_df, cate_cols, num_cols, device, batch_size=batch_size)
            logger.info(f"Train Metric (eval mode): {train_metric_eval}")
            
            # 验证
            val_metrics = valid_epoch(model, val_loader, criterion, device)
            logger.info(f"Valid Metric: {val_metrics}")
            if use_ema:
                ema.restore(model)
            
            val_mae = val_metrics.get('mean_absolute_error', float('inf'))
            
            # 学习率调度（notebook 中的逻辑）
            if scheduler is not None:
                scheduler.step(val_mae)
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f"Current Learning Rate: {current_lr}")
            
            # 早停检查（notebook 中的逻辑）
            current_valid_mae = val_mae
            if current_valid_mae < best_val_mae - early_stopping_min_delta:
                best_val_mae = current_valid_mae
                patience_counter = 0
                # 保存最佳模型
                if use_ema:
                    ema.apply_shadow(model)
                    best_model_state = copy.deepcopy(model.state_dict())
                    ema.restore(model)
                else:
                    best_model_state = copy.deepcopy(model.state_dict())
                logger.info(f"Best Valid MAE improved to: {best_val_mae:.6f}")
            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience: {patience_counter}/{early_stopping_patience}")
            
            # 早停
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                # 加载最佳模型
                if best_model_state is not None:
                    model.load_state_dict(best_model_state)
                    model_loaded = True
                break
        
        # 加载最佳模型（如果训练完成但还没有加载）
        if use_swa and swa_n > 0:
            if swa_update_bn and update_bn is not None:
                update_bn(train_loader, swa_model)
            best_model_state = copy.deepcopy(swa_model.module.state_dict())
            model_loaded = False
        elif use_swa and swa_n == 0:
            logger.warning("SWA enabled but no SWA updates were applied; using best base model")

        if best_model_state is not None and not model_loaded:
            model.load_state_dict(best_model_state)
        
        best_model = model
        val_mae = best_val_mae
        
        # 保存模型（如果指定了保存目录）
        if model_save_dir:
            os.makedirs(model_save_dir, exist_ok=True)
            model_path = os.path.join(model_save_dir, 'model_best.pth')
            # 将模型移到 CPU 再保存，避免 GPU 内存问题
            model_state = best_model.state_dict()
            # 确保所有张量都在 CPU 上
            cpu_state = {k: v.cpu() if isinstance(v, torch.Tensor) else v 
                        for k, v in model_state.items()}
            # 先保存到临时文件，再移动，确保原子性
            temp_path = model_path + '.tmp'
            try:
                torch.save({'model': cpu_state}, temp_path)
                # 原子性移动（shutil 已在文件开头导入）
                shutil.move(temp_path, model_path)
                logger.info(f"Model saved to {model_path}")
            except Exception as e:
                logger.error(f"Failed to save model to {model_path}: {e}")
                # 清理临时文件
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                raise
    
        logger.info(f"Training completed. Best Val MAE: {val_mae:.4f}")
        
        # 非 KFold 模式，返回 None 作为 oof_pre, train_pre_eval, y_pre
        return best_model, val_mae, None, None, None
