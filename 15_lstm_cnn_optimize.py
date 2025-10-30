#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15_lstm_cnn_optimize.py

LSTM-CNN混合模型超参数调优脚本
使用Optuna进行贝叶斯优化，针对LSTM-CNN架构的特点设计参数空间

运行示例：
python 15_lstm_cnn_optimize.py --n_trials 50 --study_name lstm_cnn_study
"""

import argparse
import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import joblib
import warnings
warnings.filterwarnings('ignore')

# 导入模型定义（假设在同一目录下）
import sys
sys.path.append('.')

# ==================== 参数设置 ====================
parser = argparse.ArgumentParser(description="LSTM-CNN Hyperparameter Optimization")
parser.add_argument('--data', type=str, default='outputs/5_data_balanced.csv', 
                   help='数据文件路径')
parser.add_argument('--n_trials', type=int, default=50, 
                   help='优化试验次数')
parser.add_argument('--study_name', type=str, default='lstm_cnn_optimization',
                   help='研究名称')
parser.add_argument('--cv_folds', type=int, default=3,
                   help='交叉验证折数')
parser.add_argument('--max_epochs', type=int, default=50,
                   help='每次试验的最大训练轮数')
parser.add_argument('--patience', type=int, default=10,
                   help='早停耐心值')
parser.add_argument('--timeout', type=int, default=3600,
                   help='优化超时时间（秒）')

args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ==================== 数据加载 ====================
def load_dataset(path):
    """加载数据集"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件 {path} 不存在")
    
    df = pd.read_csv(path)
    X = df.drop(columns=['machine_failure']).values.astype(np.float32)
    y = df['machine_failure'].values.astype(np.int64)
    return X, y

# ==================== 模型定义 ====================
class CNNBranch(nn.Module):
    def __init__(self, input_dim, filters, kernel_size, num_layers, dropout):
        super(CNNBranch, self).__init__()
        
        layers = []
        in_channels = 1
        
        for i in range(num_layers):
            out_channels = filters * (2 ** i) if i > 0 else filters
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels
        
        self.cnn_layers = nn.Sequential(*layers)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x):
        x = x.transpose(1, 2)
        batch_size, features, seq_len = x.shape
        x = x.view(batch_size * features, 1, seq_len)
        x = self.cnn_layers(x)
        x = self.adaptive_pool(x).squeeze(-1)
        x = x.view(batch_size, -1)
        return x

class LSTMBranch(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, bidirectional=False):
        super(LSTMBranch, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        if self.lstm.bidirectional:
            forward_hidden = h_n[-2]
            backward_hidden = h_n[-1]
            hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            hidden = h_n[-1]
        
        return self.dropout(hidden)

class AttentionFusion(nn.Module):
    def __init__(self, cnn_dim, lstm_dim, fusion_dim, attention_dim):
        super(AttentionFusion, self).__init__()
        
        self.cnn_proj = nn.Linear(cnn_dim, fusion_dim)
        self.lstm_proj = nn.Linear(lstm_dim, fusion_dim)
        
        self.attention = nn.Sequential(
            nn.Linear(fusion_dim * 2, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 2),
            nn.Softmax(dim=1)
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
    def forward(self, cnn_features, lstm_features):
        cnn_proj = self.cnn_proj(cnn_features)
        lstm_proj = self.lstm_proj(lstm_features)
        
        concat_features = torch.cat([cnn_proj, lstm_proj], dim=1)
        attention_weights = self.attention(concat_features)
        
        weighted_cnn = attention_weights[:, 0:1] * cnn_proj
        weighted_lstm = attention_weights[:, 1:2] * lstm_proj
        fused_features = weighted_cnn + weighted_lstm
        
        output = self.fusion_layer(fused_features)
        return output, attention_weights

class LSTMCNNHybrid(nn.Module):
    def __init__(self, input_dim, seq_len, 
                 cnn_filters, cnn_kernel_size, cnn_layers,
                 lstm_hidden, lstm_layers, bidirectional,
                 fusion_dim, attention_dim, dropout):
        super(LSTMCNNHybrid, self).__init__()
        
        self.cnn_branch = CNNBranch(
            input_dim, cnn_filters, cnn_kernel_size, cnn_layers, dropout
        )
        
        self.lstm_branch = LSTMBranch(
            input_dim, lstm_hidden, lstm_layers, dropout, bidirectional
        )
        
        cnn_output_dim = cnn_filters * (2 ** (cnn_layers - 1)) * input_dim
        lstm_output_dim = lstm_hidden * 2 if bidirectional else lstm_hidden
        
        self.attention_fusion = AttentionFusion(
            cnn_output_dim, lstm_output_dim, fusion_dim, attention_dim
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 1)
        )
        
    def forward(self, x):
        cnn_features = self.cnn_branch(x)
        lstm_features = self.lstm_branch(x)
        fused_features, attention_weights = self.attention_fusion(cnn_features, lstm_features)
        output = self.classifier(fused_features)
        return output, attention_weights

# ==================== 数据预处理 ====================
def create_sequences(X, y, seq_len):
    """创建时序序列"""
    sequences, labels = [], []
    for i in range(len(X) - seq_len + 1):
        sequences.append(X[i:i+seq_len])
        labels.append(y[i+seq_len-1])
    return np.array(sequences), np.array(labels)

def prepare_data(X, y, seq_len):
    """准备训练数据"""
    # 创建序列
    X_seq, y_seq = create_sequences(X, y, seq_len)
    
    # 标准化
    scaler = StandardScaler()
    B, T, F = X_seq.shape
    X_scaled = scaler.fit_transform(X_seq.reshape(-1, F)).reshape(B, T, F)
    
    return X_scaled, y_seq, scaler

# ==================== 模型训练和评估 ====================
def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, 
                      max_epochs, patience, device):
    """训练和评估模型"""
    best_auc = 0.0
    patience_counter = 0
    
    for epoch in range(max_epochs):
        # 训练
        model.train()
        train_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output, _ = model(data)
            loss = criterion(output.squeeze(), target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # 验证
        model.eval()
        val_probs, val_labels = [], []
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output, _ = model(data)
                probs = torch.sigmoid(output.squeeze()).cpu().numpy()
                val_probs.extend(probs)
                val_labels.extend(target.cpu().numpy())
        
        val_auc = roc_auc_score(val_labels, val_probs)
        
        # 早停检查
        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    return best_auc

def cross_validate(params, X, y, cv_folds, max_epochs, patience):
    """交叉验证评估"""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    aucs = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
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
        
        train_loader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=params['batch_size'], shuffle=False)
        
        # 创建模型
        input_dim = X_train_seq.shape[2]
        model = LSTMCNNHybrid(
            input_dim=input_dim,
            seq_len=params['seq_len'],
            cnn_filters=params['cnn_filters'],
            cnn_kernel_size=params['cnn_kernel_size'],
            cnn_layers=params['cnn_layers'],
            lstm_hidden=params['lstm_hidden'],
            lstm_layers=params['lstm_layers'],
            bidirectional=params['bidirectional'],
            fusion_dim=params['fusion_dim'],
            attention_dim=params['attention_dim'],
            dropout=params['dropout']
        ).to(device)
        
        # 损失函数和优化器
        pos_count = np.sum(y_train_seq)
        neg_count = len(y_train_seq) - pos_count
        pos_weight = torch.tensor(neg_count / max(pos_count, 1), dtype=torch.float32).to(device)
        
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=params['learning_rate'], 
            weight_decay=params['weight_decay']
        )
        
        # 训练和评估
        fold_auc = train_and_evaluate(
            model, train_loader, val_loader, criterion, optimizer,
            max_epochs, patience, device
        )
        aucs.append(fold_auc)
    
    return np.mean(aucs)

# ==================== 优化目标函数 ====================
def objective(trial):
    """Optuna优化目标函数"""
    
    # 定义参数空间
    params = {
        # 序列参数
        'seq_len': trial.suggest_int('seq_len', 15, 50),
        
        # CNN参数
        'cnn_filters': trial.suggest_categorical('cnn_filters', [32, 64, 128]),
        'cnn_kernel_size': trial.suggest_int('cnn_kernel_size', 3, 7, step=2),
        'cnn_layers': trial.suggest_int('cnn_layers', 1, 3),
        
        # LSTM参数
        'lstm_hidden': trial.suggest_categorical('lstm_hidden', [64, 128, 256]),
        'lstm_layers': trial.suggest_int('lstm_layers', 1, 3),
        'bidirectional': trial.suggest_categorical('bidirectional', [True, False]),
        
        # 融合参数
        'fusion_dim': trial.suggest_categorical('fusion_dim', [32, 64, 128]),
        'attention_dim': trial.suggest_categorical('attention_dim', [16, 32, 64]),
        
        # 训练参数
        'learning_rate': trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
        'dropout': trial.suggest_float('dropout', 0.1, 0.5),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
    }
    
    try:
        # 交叉验证评估
        auc = cross_validate(
            params, X, y, args.cv_folds, args.max_epochs, args.patience
        )
        return auc
    except Exception as e:
        print(f"Trial failed: {e}")
        return 0.0

# ==================== 主程序 ====================
if __name__ == "__main__":
    print("Loading data...")
    X, y = load_dataset(args.data)
    print(f"Data shape: {X.shape}, Labels: {np.bincount(y)}")
    
    # 创建研究
    study = optuna.create_study(
        direction='maximize',
        study_name=args.study_name,
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    print(f"Starting optimization with {args.n_trials} trials...")
    start_time = time.time()
    
    # 运行优化
    study.optimize(
        objective, 
        n_trials=args.n_trials,
        timeout=args.timeout,
        show_progress_bar=True
    )
    
    optimization_time = time.time() - start_time
    
    # 输出结果
    print(f"\n=== Optimization Results ===")
    print(f"Optimization time: {optimization_time:.2f} seconds")
    print(f"Number of finished trials: {len(study.trials)}")
    print(f"Best trial AUC: {study.best_value:.4f}")
    
    print(f"\nBest parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # 保存结果
    os.makedirs('outputs', exist_ok=True)
    
    # 保存最佳参数
    best_params = study.best_params.copy()
    best_params['best_auc'] = study.best_value
    best_params['optimization_time'] = optimization_time
    best_params['n_trials'] = len(study.trials)
    
    with open('outputs/lstm_cnn_best_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    
    # 保存所有试验结果
    trials_df = study.trials_dataframe()
    trials_df.to_csv('outputs/lstm_cnn_optimization_trials.csv', index=False)
    
    # 参数重要性分析
    try:
        importance = optuna.importance.get_param_importances(study)
        print(f"\n=== Parameter Importance ===")
        for param, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            print(f"  {param}: {imp:.4f}")
        
        # 保存重要性分析
        importance_df = pd.DataFrame([
            {'parameter': param, 'importance': imp} 
            for param, imp in importance.items()
        ]).sort_values('importance', ascending=False)
        importance_df.to_csv('outputs/lstm_cnn_param_importance.csv', index=False)
        
    except Exception as e:
        print(f"Parameter importance analysis failed: {e}")
    
    # 生成优化可视化
    try:
        import matplotlib.pyplot as plt
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 优化历史
        axes[0, 0].plot([t.value for t in study.trials if t.value is not None])
        axes[0, 0].set_title('LSTM-CNN优化历史')
        axes[0, 0].set_xlabel('试验次数')
        axes[0, 0].set_ylabel('AUC')
        
        # 参数重要性
        if 'importance' in locals():
            params = list(importance.keys())[:10]  # 前10个重要参数
            values = [importance[p] for p in params]
            axes[0, 1].barh(params, values)
            axes[0, 1].set_title('参数重要性 (前10名)')
            axes[0, 1].set_xlabel('重要性')
        
        # 参数分布（以learning_rate为例）
        lr_values = [t.params.get('learning_rate') for t in study.trials 
                    if t.params.get('learning_rate') is not None]
        if lr_values:
            axes[1, 0].hist(lr_values, bins=20, alpha=0.7)
            axes[1, 0].set_title('学习率分布')
            axes[1, 0].set_xlabel('学习率')
            axes[1, 0].set_ylabel('频次')
        
        # 最佳试验的参数
        best_trial_params = list(study.best_params.keys())[:8]  # 前8个参数
        best_trial_values = [study.best_params[p] for p in best_trial_params]
        axes[1, 1].barh(best_trial_params, 
                       [float(v) if isinstance(v, (int, float)) else hash(str(v)) % 100 
                        for v in best_trial_values])
        axes[1, 1].set_title('最佳试验参数')
        axes[1, 1].set_xlabel('参数值')
        
        plt.tight_layout()
        plt.savefig('outputs/lstm_cnn_optimization_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"Visualization generation failed: {e}")
    
    print(f"\nResults saved to:")
    print(f"  - Best parameters: outputs/lstm_cnn_best_params.json")
    print(f"  - All trials: outputs/lstm_cnn_optimization_trials.csv")
    print(f"  - Parameter importance: outputs/lstm_cnn_param_importance.csv")
    print(f"  - Visualization: outputs/lstm_cnn_optimization_analysis.png")
    
    # 推荐的训练命令
    print(f"\n=== Recommended Training Command ===")
    cmd_parts = ["python 10_lstm_cnn_training.py"]
    for key, value in study.best_params.items():
        if key in ['seq_len', 'cnn_filters', 'cnn_kernel_size', 'cnn_layers',
                  'lstm_hidden', 'lstm_layers', 'fusion_dim', 'attention_dim', 'batch_size']:
            cmd_parts.append(f"--{key} {value}")
        elif key == 'learning_rate':
            cmd_parts.append(f"--lr {value}")
        elif key == 'bidirectional' and value:
            cmd_parts.append(f"--{key}")
        elif key in ['dropout', 'weight_decay']:
            cmd_parts.append(f"--{key} {value}")
    
    print(" ".join(cmd_parts))