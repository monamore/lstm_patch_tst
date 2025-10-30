#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15_patch_tst_optimize.py

PatchTST模型专门超参数调优脚本（纯贝叶斯优化）
- 使用Optuna贝叶斯优化，无网格搜索
- 将patch_size纳入贝叶斯优化参数空间
- 添加学习率调度器（ReduceLROnPlateau + CosineAnnealing）
- 优化参数搜索空间，重点调优关键参数

运行示例：
python 15_patch_tst_optimize.py --n_trials 60 --study_name patch_tst_bayes_study

# 标准运行（推荐）
python 15_patch_tst_optimize.py --n_trials 80 --study_name patch_tst_bayes_study

# 快速测试
python 15_patch_tst_optimize.py --n_trials 10 --cv_folds 2 --max_epochs 20

# 自定义学习率调度器
python 15_patch_tst_optimize.py --scheduler_type plateau --n_trials 40

"""

import argparse
import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==================== 参数设置 ====================
parser = argparse.ArgumentParser(description="PatchTST Model Hyperparameter Optimization (Bayesian Only)")
parser.add_argument('--data', type=str, default='outputs/5_data_balanced.csv', 
                   help='数据文件路径')
parser.add_argument('--n_trials', type=int, default=48, 
                   help='贝叶斯优化试验次数')
parser.add_argument('--study_name', type=str, default='patch_tst_bayesian_optimization',
                   help='研究名称')
parser.add_argument('--cv_folds', type=int, default=5,
                   help='交叉验证折数')
parser.add_argument('--max_epochs', type=int, default=120,
                   help='每次试验的最大训练轮数')
parser.add_argument('--patience', type=int, default=12,
                   help='早停耐心值')
parser.add_argument('--timeout', type=int, default=3600,
                   help='优化超时时间（秒）')
parser.add_argument('--scheduler_type', type=str, choices=['plateau', 'cosine', 'both'], 
                   default='both', help='学习率调度器类型')
# GPU增强：数据加载与混合精度开关
parser.add_argument('--num_workers', type=int, default=0, help='DataLoader线程数')
parser.add_argument('--pin_memory', action='store_true', help='CUDA下开启pin_memory')
parser.add_argument('--amp', action='store_true', help='启用混合精度训练')

args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True
    print("CuDNN benchmark enabled")
# AMP开关（仅CUDA有效）
amp_enabled = getattr(args, 'amp', False) and device.type == 'cuda'

# ==================== 数据加载 ====================
def load_dataset(path):
    """加载数据集"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件 {path} 不存在")
    
    df = pd.read_csv(path)
    X = df.drop(columns=['machine_failure']).values.astype(np.float32)
    y = df['machine_failure'].values.astype(np.int64)
    return X, y

# ==================== PatchTST模型定义 ====================
class PatchEmbedding(nn.Module):
    def __init__(self, patch_size, input_dim, d_model):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.input_dim = input_dim
        self.d_model = d_model
        
        # 线性投影层
        self.projection = nn.Linear(patch_size * input_dim, d_model)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        batch_size, seq_len, input_dim = x.shape
        
        # 计算patch数量
        num_patches = seq_len // self.patch_size
        if num_patches == 0:
            num_patches = 1
            effective_seq_len = seq_len
        else:
            effective_seq_len = num_patches * self.patch_size
        
        # 截取有效长度
        x = x[:, :effective_seq_len, :]
        
        # 重塑为patches
        x = x.view(batch_size, num_patches, self.patch_size * input_dim)
        
        # 线性投影
        x = self.projection(x)
        
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        # 线性变换
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # 注意力计算
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 应用注意力权重
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        # 输出投影
        output = self.W_o(attn_output)
        
        return output

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super(TransformerBlock, self).__init__()
        
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # 自注意力 + 残差连接
        attn_output = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))
        
        # 前馈网络 + 残差连接
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class PatchTSTModel(nn.Module):
    def __init__(self, input_dim, seq_len, patch_size, d_model, n_heads, 
                 d_ff, num_layers, dropout):
        super(PatchTSTModel, self).__init__()
        
        # Patch嵌入
        self.patch_embedding = PatchEmbedding(patch_size, input_dim, d_model)
        
        # 位置编码
        num_patches = max(1, seq_len // patch_size)
        self.pos_encoding = nn.Parameter(torch.randn(1, num_patches, d_model))
        
        # Transformer层
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
    def forward(self, x):
        # Patch嵌入
        x = self.patch_embedding(x)
        
        # 添加位置编码
        x = x + self.pos_encoding[:, :x.size(1), :]
        
        # Transformer层
        for transformer in self.transformer_blocks:
            x = transformer(x)
        
        # 全局平均池化
        x = x.mean(dim=1)
        
        # 分类
        output = self.classifier(x)
        
        return output

# ==================== 数据预处理 ====================
def create_sequences(X, y, seq_len):
    """创建时间序列"""
    if len(X) < seq_len:
        raise ValueError(f"数据长度 {len(X)} 小于序列长度 {seq_len}")
    
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len + 1):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len-1])
    
    return np.array(X_seq), np.array(y_seq)

def prepare_data(X, y, seq_len):
    """准备训练数据"""
    X_seq, y_seq = create_sequences(X, y, seq_len)
    
    # 标准化
    B, T, F = X_seq.shape
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_seq.reshape(-1, F)).reshape(B, T, F)
    
    return X_scaled, y_seq, scaler

# ==================== 训练和评估函数 ====================
def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, 
                      max_epochs, patience, device, scheduler_type='both'):
    """训练和评估函数，包含学习率调度器与AMP"""
    best_auc = 0.0
    patience_counter = 0

    # 初始化学习率调度器
    schedulers = {}
    if scheduler_type in ['plateau', 'both']:
        schedulers['plateau'] = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, verbose=False
        )
    if scheduler_type in ['cosine', 'both']:
        schedulers['cosine'] = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=1e-6
        )

    # AMP梯度缩放
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    for epoch in range(max_epochs):
        # 训练
        model.train()
        train_loss = 0.0
        for data, target in train_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                output = model(data)
                loss = criterion(output.squeeze(), target)

            scaler.scale(loss).backward()
            # AMP下梯度裁剪需要先unscale
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()

        # 验证
        model.eval()
        val_probs, val_labels = [], []
        val_loss = 0.0
        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    output = model(data)
                    loss = criterion(output.squeeze(), target)
                val_loss += loss.item()

                probs = torch.sigmoid(output.squeeze()).cpu().numpy()
                val_probs.extend(probs)
                val_labels.extend(target.cpu().numpy())

        val_auc = roc_auc_score(val_labels, val_probs)

        # 更新学习率调度器
        if 'plateau' in schedulers:
            schedulers['plateau'].step(val_auc)
        if 'cosine' in schedulers:
            schedulers['cosine'].step()

        # 早停检查
        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return best_auc

def cross_validate(params, X, y, cv_folds, max_epochs, patience, scheduler_type):
    """交叉验证评估"""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    aucs = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        try:
            # 准备数据
            X_train_fold, y_train_fold = X[train_idx], y[train_idx]
            X_val_fold, y_val_fold = X[val_idx], y[val_idx]
            
            # 创建序列
            X_train_seq, y_train_seq, scaler = prepare_data(
                X_train_fold, y_train_fold, params['seq_len']
            )
            X_val_seq, y_val_seq = create_sequences(X_val_fold, y_val_fold, params['seq_len'])
            
            # 标准化验证集
            B_val, T, F = X_val_seq.shape
            X_val_scaled = scaler.transform(X_val_seq.reshape(-1, F)).reshape(B_val, T, F)
            
            # 创建数据加载器
            train_dataset = TensorDataset(
                torch.tensor(X_train_seq, dtype=torch.float32),
                torch.tensor(y_train_seq, dtype=torch.float32)
            )
            val_dataset = TensorDataset(
                torch.tensor(X_val_scaled, dtype=torch.float32),
                torch.tensor(y_val_seq, dtype=torch.float32)
            )
            
            train_loader = DataLoader(
                train_dataset,
                batch_size=params['batch_size'],
                shuffle=True,
                num_workers=getattr(args, 'num_workers', 0),
                pin_memory=(device.type == 'cuda' and getattr(args, 'pin_memory', False)),
                persistent_workers=(getattr(args, 'num_workers', 0) > 0)
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=params['batch_size'],
                shuffle=False,
                num_workers=getattr(args, 'num_workers', 0),
                pin_memory=(device.type == 'cuda' and getattr(args, 'pin_memory', False)),
                persistent_workers=(getattr(args, 'num_workers', 0) > 0)
            )
            
            # 创建模型
            model = PatchTSTModel(
                input_dim=X_train_seq.shape[2],
                seq_len=params['seq_len'],
                patch_size=params['patch_size'],
                d_model=params['d_model'],
                n_heads=params['n_heads'],
                d_ff=params['d_ff'],
                num_layers=params['num_layers'],
                dropout=params['dropout']
            ).to(device)
            
            # 使用AdamW优化器
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=params['learning_rate'],
                weight_decay=params.get('weight_decay', 1e-4),
                betas=(0.9, 0.999),
                eps=1e-8
            )
            
            criterion = nn.BCEWithLogitsLoss()
            
            # 训练和评估
            auc = train_and_evaluate(
                model, train_loader, val_loader, criterion, optimizer,
                max_epochs, patience, device, scheduler_type
            )
            aucs.append(auc)
            
        except Exception as e:
            print(f"Fold {fold} failed: {e}")
            aucs.append(0.0)
    
    return np.mean(aucs)

# ==================== 贝叶斯优化目标函数 ====================
def objective(trial):
    """贝叶斯优化目标函数"""
    # 定义参数搜索空间
    params = {
        # 核心参数：patch_size（纳入贝叶斯优化）
        'patch_size': trial.suggest_categorical('patch_size', [2, 3, 4, 5, 6, 8, 10, 12]),
        
        # 序列参数
        'seq_len': trial.suggest_int('seq_len', 20, 60, step=5),
        
        # Transformer架构参数
        'd_model': trial.suggest_categorical('d_model', [32, 64, 128, 256]),
        'n_heads': trial.suggest_categorical('n_heads', [2, 4, 8]),
        'd_ff': trial.suggest_categorical('d_ff', [64, 128, 256, 512]),
        'num_layers': trial.suggest_int('num_layers', 1, 4),
        
        # 训练参数
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
        'dropout': trial.suggest_float('dropout', 0.1, 0.5),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
    }
    
    # 确保n_heads能整除d_model
    if params['d_model'] % params['n_heads'] != 0:
        # 调整n_heads为d_model的因子
        valid_heads = [h for h in [2, 4, 8] if params['d_model'] % h == 0]
        if valid_heads:
            params['n_heads'] = valid_heads[0]
        else:
            params['n_heads'] = 2
            params['d_model'] = 64
    
    # 确保patch_size不超过序列长度
    if params['patch_size'] > params['seq_len']:
        params['patch_size'] = min(params['patch_size'], params['seq_len'])
    
    try:
        # 交叉验证评估
        auc = cross_validate(
            params, X, y, args.cv_folds, args.max_epochs, args.patience, args.scheduler_type
        )
        return auc
    except Exception as e:
        print(f"Trial failed: {e}")
        return 0.0

# ==================== 主程序 ====================
if __name__ == "__main__":
    print("=== PatchTST模型超参数优化（纯贝叶斯优化） ===")
    print("Loading data...")
    X, y = load_dataset(args.data)
    print(f"Data shape: {X.shape}, Labels: {np.bincount(y)}")
    
    os.makedirs('outputs', exist_ok=True)
    
    # 创建贝叶斯优化研究
    study = optuna.create_study(
        direction='maximize',
        study_name=args.study_name,
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=20)
    )
    
    print(f"Starting Bayesian optimization with {args.n_trials} trials...")
    start_time = time.time()
    
    # 运行贝叶斯优化
    study.optimize(
        objective, 
        n_trials=args.n_trials,
        timeout=args.timeout,
        show_progress_bar=True
    )
    
    optimization_time = time.time() - start_time
    
    # ==================== 结果保存和分析 ====================
    print(f"\n=== PatchTST贝叶斯优化结果 ===")
    print(f"优化时间: {optimization_time:.2f} 秒")
    print(f"完成试验数: {len(study.trials)}")
    print(f"最佳AUC: {study.best_value:.4f}")
    
    print(f"\n最佳参数:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # 保存最佳参数
    best_params = study.best_params.copy()
    best_params['best_auc'] = study.best_value
    best_params['optimization_time'] = optimization_time
    best_params['n_trials'] = len(study.trials)
    best_params['model_type'] = 'PatchTST_Bayesian'
    best_params['optimization_method'] = 'Bayesian_Only'
    best_params['scheduler_type'] = args.scheduler_type
    
    with open('outputs/patch_tst_best_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    
    # 保存试验历史
    trials_df = study.trials_dataframe()
    trials_df.to_csv('outputs/patch_tst_optimization_trials.csv', index=False)
    
    # 参数重要性分析
    try:
        importance = optuna.importance.get_param_importances(study)
        print(f"\n=== 参数重要性分析 ===")
        for param, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            print(f"  {param}: {imp:.4f}")
        
        importance_df = pd.DataFrame([
            {'parameter': param, 'importance': imp} 
            for param, imp in importance.items()
        ]).sort_values('importance', ascending=False)
        importance_df.to_csv('outputs/patch_tst_param_importance.csv', index=False)
        
    except Exception as e:
        print(f"参数重要性分析失败: {e}")
    
    # 生成可视化
    try:
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 优化历史
        trial_values = [t.value for t in study.trials if t.value is not None]
        axes[0, 0].plot(trial_values)
        axes[0, 0].set_title('PatchTST贝叶斯优化历史')
        axes[0, 0].set_xlabel('试验次数')
        axes[0, 0].set_ylabel('AUC')
        axes[0, 0].grid(True)
        
        # 参数重要性
        if 'importance' in locals():
            params = list(importance.keys())[:8]
            values = [importance[p] for p in params]
            axes[0, 1].barh(params, values)
            axes[0, 1].set_title('参数重要性')
            axes[0, 1].set_xlabel('重要性')
        
        # patch_size分布
        patch_values = [t.params.get('patch_size') for t in study.trials 
                       if t.params.get('patch_size') is not None]
        if patch_values:
            axes[0, 2].hist(patch_values, bins=10, alpha=0.7, color='skyblue')
            axes[0, 2].set_title('补丁大小分布')
            axes[0, 2].set_xlabel('补丁大小')
            axes[0, 2].set_ylabel('频次')
        
        # d_model分布
        d_model_values = [t.params.get('d_model') for t in study.trials 
                         if t.params.get('d_model') is not None]
        if d_model_values:
            axes[1, 0].hist(d_model_values, bins=10, alpha=0.7, color='lightgreen')
            axes[1, 0].set_title('d_model分布')
            axes[1, 0].set_xlabel('d_model')
            axes[1, 0].set_ylabel('频次')
        
        # 学习率分布
        lr_values = [t.params.get('learning_rate') for t in study.trials 
                    if t.params.get('learning_rate') is not None]
        if lr_values:
            axes[1, 1].hist(lr_values, bins=20, alpha=0.7, color='orange')
            axes[1, 1].set_title('学习率分布')
            axes[1, 1].set_xlabel('学习率')
            axes[1, 1].set_ylabel('频次')
            axes[1, 1].set_xscale('log')
        
        # patch_size vs AUC散点图
        if patch_values and trial_values:
            patch_auc_pairs = [(t.params.get('patch_size'), t.value) 
                              for t in study.trials 
                              if t.params.get('patch_size') is not None and t.value is not None]
            if patch_auc_pairs:
                patches, aucs = zip(*patch_auc_pairs)
                axes[1, 2].scatter(patches, aucs, alpha=0.6, color='red')
                axes[1, 2].set_title('补丁大小 vs AUC')
                axes[1, 2].set_xlabel('补丁大小')
                axes[1, 2].set_ylabel('AUC')
        
        plt.tight_layout()
        plt.savefig('outputs/patch_tst_optimization_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"可视化生成失败: {e}")
    
    print(f"\n结果已保存到:")
    print(f"  - 最佳参数: outputs/patch_tst_best_params.json")
    print(f"  - 所有试验: outputs/patch_tst_optimization_trials.csv")
    print(f"  - 参数重要性: outputs/patch_tst_param_importance.csv")
    print(f"  - 可视化分析: outputs/patch_tst_optimization_analysis.png")
    
    # 推荐的训练命令
    print(f"\n=== 推荐的训练命令 ===")
    cmd_parts = ["python 10_patch_tst_train.py"]
    for key, value in study.best_params.items():
        if key in ['patch_size', 'd_model', 'n_heads', 'd_ff', 'num_layers', 'batch_size']:
            cmd_parts.append(f"--{key} {value}")
        elif key == 'seq_len':
            cmd_parts.append(f"--sequence_length {value}")
        elif key == 'learning_rate':
            cmd_parts.append(f"--lr {value}")
        elif key == 'dropout':
            cmd_parts.append(f"--dropout {value}")
        elif key == 'weight_decay':
            cmd_parts.append(f"--weight_decay {value}")
    
    print(" ".join(cmd_parts))
    
    print(f"\n=== PatchTST贝叶斯优化完成 ===")
    print(f"最佳配置已找到，AUC: {study.best_value:.4f}")
    print(f"优化方法: 纯贝叶斯优化（Optuna TPE）")
    print(f"学习率调度器: {args.scheduler_type}")    
    print(f"所有参数（包括patch_size）均通过贝叶斯优化确定")
