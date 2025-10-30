#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
python 15_lstm_optimize.py --data outputs2/train_lstm.csv --n_trials 30 

LSTM模型专门超参数调优脚本（随机+贝叶斯两阶段优化）
- 先用随机采样进行粗搜索（RandomSampler）
- 再用贝叶斯优化（TPE）进行精细搜索
- 添加学习率调度器（ReduceLROnPlateau + CosineAnnealing）
- 优化参数搜索空间，重点调优hidden_size和learning_rate
- 使用AdamW优化器

运行示例：
python 15_lstm_optimize.py --n_trials 50 --coarse_trials 15 --study_name lstm_2stage

# 标准两阶段优化（推荐）
python 15_lstm_optimize.py --n_trials 80 --coarse_trials 24 --study_name lstm_2stage

# 快速测试
python 15_lstm_optimize.py --n_trials 10 --coarse_trials 3 --cv_folds 2 --max_epochs 20

# 自定义学习率调度器
python 15_lstm_optimize.py --n_trials 50 --coarse_trials 15 --scheduler_type plateau

# 长时间优化
python 15_lstm_optimize.py --n_trials 150 --coarse_trials 45 --timeout 7200 --max_epochs 100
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
from optuna.samplers import TPESampler, RandomSampler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==================== 参数设置 ====================
parser = argparse.ArgumentParser(description="LSTM Model Hyperparameter Optimization (Random + Bayesian Two-Stage)")
parser.add_argument('--data', type=str, default='outputs/8_data_feat_sel2lstm.csv', 
                   help='数据文件路径')
parser.add_argument('--n_trials', type=int, default=30, 
                   help='总试验次数（粗搜+精搜）')
parser.add_argument('--coarse_trials', type=int, default=15,
                   help='随机粗搜索试验次数')
parser.add_argument('--study_name', type=str, default='lstm_2stage_optimization',
                   help='研究名称')
parser.add_argument('--cv_folds', type=int, default=5,
                   help='交叉验证折数')
parser.add_argument('--max_epochs', type=int, default=120,
                   help='每次试验的最大训练轮数')
parser.add_argument('--patience', type=int, default=12,
                   help='早停耐心值')
parser.add_argument('--timeout', type=int, default=3600,
                   help='优化超时时间（秒），将按阶段划分')
parser.add_argument('--scheduler_type', type=str, choices=['plateau', 'cosine', 'both'], 
                   default='both', help='学习率调度器类型')
parser.add_argument('--seed', type=int, default=42, help='随机种子（用于TPE阶段）')
parser.add_argument('--num_workers', type=int, default=0, help='DataLoader线程数')
parser.add_argument('--pin_memory', action='store_true', help='CUDA下开启pin_memory')
parser.add_argument('--amp', action='store_true', help='启用混合精度训练')
# 新增：与 10_lstm_train 对齐的参数
parser.add_argument('--persistent_workers', action='store_true', help='启用DataLoader持久子进程')
parser.add_argument('--class_ratio', type=float, default=None, help='正负样本比例，自定义pos_weight=neg/pos')
parser.add_argument('--score_w1', type=float, default=0.25, help='综合评分S中Accuracy权重')
parser.add_argument('--score_w2', type=float, default=0.25, help='综合评分S中Recall权重')
parser.add_argument('--score_w3', type=float, default=0.25, help='综合评分S中Precision权重')
parser.add_argument('--score_w4', type=float, default=0.25, help='综合评分S中(1-FPR)权重')

args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True
    print("CuDNN benchmark enabled")

amp_enabled = getattr(args, 'amp', False) and device.type == 'cuda'

# ==================== 数据加载 ====================
def load_dataset(path):
    """加载数据集"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件 {path} 不存在")
    df = pd.read_csv(path)
    # 自动识别标签列：优先常用名称，否则回退最后一列
    label_candidates = [
        'Machine failure', 'machine_failure', 'machine failure',
        'Machine_failure', 'label', 'target'
    ]
    label_col = next((c for c in label_candidates if c in df.columns), df.columns[-1])
    # 排除标签与可选的 sample_weight 列
    drop_cols = [label_col] + (["sample_weight"] if "sample_weight" in df.columns else [])
    X = df.drop(columns=drop_cols).values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)
    return X, y

# ==================== LSTM模型定义 ====================
class BiLSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_size, num_layers, dropout, bidirectional=True):
        super(BiLSTMModel, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # 计算LSTM输出维度
        lstm_output_dim = hidden_size * 2 if bidirectional else hidden_size
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_output_dim, lstm_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_output_dim // 2, 1)
        )
        
    def forward(self, x):
        # LSTM前向传播
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 使用最后一个时间步的隐藏状态
        if self.lstm.bidirectional:
            # 双向LSTM：连接前向和后向的最后隐藏状态
            forward_hidden = h_n[-2]  # 前向最后层
            backward_hidden = h_n[-1]  # 后向最后层
            final_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
        else:
            final_hidden = h_n[-1]  # 单向LSTM最后层
        
        # 分类
        output = self.classifier(final_hidden)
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
    best_val_loss = float('inf')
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
            best_val_loss = val_loss / max(len(val_loader), 1)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    return best_auc, float(best_val_loss)

def cross_validate(params, X, y, cv_folds, max_epochs, patience, scheduler_type):
    """交叉验证评估"""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    aucs = []
    val_losses = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        # 准备数据
        X_train_fold, y_train_fold = X[train_idx], y[train_idx]
        X_val_fold, y_val_fold = X[val_idx], y[val_idx]
        
        # 创建序列（不先标准化，先做特征筛选）
        X_train_seq, y_train_seq = create_sequences(X_train_fold, y_train_fold, params['seq_len'])
        X_val_seq, y_val_seq = create_sequences(X_val_fold, y_val_fold, params['seq_len'])
        
        # 计算训练集特征方差并选择Top-K特征
        _, _, F = X_train_seq.shape
        keep_ratio = float(params.get('keep_ratio', 1.0))
        k = max(1, int(F * keep_ratio))
        var_per_feat = np.var(X_train_seq.reshape(-1, F), axis=0)
        top_idx = np.argsort(var_per_feat)[-k:]
        
        # 根据选择的特征子集进行过滤
        X_train_sel = X_train_seq[:, :, top_idx]
        X_val_sel = X_val_seq[:, :, top_idx]
        
        # 标准化（仅在所选特征上拟合）
        B_train, T, kF = X_train_sel.shape
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_sel.reshape(-1, kF)).reshape(B_train, T, kF)
        
        B_val, T, kF = X_val_sel.shape
        X_val_scaled = scaler.transform(X_val_sel.reshape(-1, kF)).reshape(B_val, T, kF)
        
        # 创建数据加载器
        train_dataset = TensorDataset(
            torch.tensor(X_train_scaled, dtype=torch.float32),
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
        persistent_workers=(getattr(args, 'persistent_workers', False) and getattr(args, 'num_workers', 0) > 0)
    )   
    val_loader = DataLoader(
        val_dataset,
        batch_size=params['batch_size'],
        shuffle=False,
        num_workers=getattr(args, 'num_workers', 0),
        pin_memory=(device.type == 'cuda' and getattr(args, 'pin_memory', False)),
        persistent_workers=(getattr(args, 'persistent_workers', False) and getattr(args, 'num_workers', 0) > 0)
    )
        
    # 创建模型
    model = BiLSTMModel(
        input_dim=X_train_scaled.shape[2],
        hidden_size=params['hidden_size'],
        num_layers=params['num_layers'],
        dropout=params['dropout'],
        bidirectional=params.get('bidirectional', True)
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
    auc, best_val_loss = train_and_evaluate(
        model, train_loader, val_loader, criterion, optimizer,
        max_epochs, patience, device, scheduler_type
    )
    aucs.append(auc)
    val_losses.append(best_val_loss)

    return np.mean(aucs), float(np.mean(val_losses))

# ==================== 贝叶斯优化目标函数 ====================
def objective(trial):
    """贝叶斯优化目标函数"""
    # 定义参数搜索空间
    params = {
        # 核心参数：序列长度
        'seq_len': trial.suggest_int('seq_len', 10, 60, step=5),
        
        # 特征筛选比例
        'keep_ratio': trial.suggest_float('keep_ratio', 0.5, 1.0),
        
        # 核心参数：学习率（对数分布）
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
        
        # LSTM架构参数
        'hidden_size': trial.suggest_categorical('hidden_size', [32, 64, 128, 256, 512]),
        'num_layers': trial.suggest_int('num_layers', 1, 4),
        'dropout': trial.suggest_float('dropout', 0.1, 0.6),
        'bidirectional': trial.suggest_categorical('bidirectional', [True, False]),
        
        # 训练参数
        'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
        'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
    }
    
    try:
        # 交叉验证评估
        auc, mean_val_loss = cross_validate(
            params, X, y, args.cv_folds, args.max_epochs, args.patience, args.scheduler_type
        )
        # 记录验证损失到Trial属性，便于后续可视化
        try:
            trial.set_user_attr('val_loss', float(mean_val_loss))
        except Exception:
            pass
        return auc
    except Exception as e:
        print(f"Trial failed: {e}")
        return 0.0

# ==================== 主程序 ====================
if __name__ == "__main__":
    print("=== LSTM模型超参数优化（随机+贝叶斯两阶段优化） ===")
    print("Loading data...")
    X, y = load_dataset(args.data)
    print(f"Data shape: {X.shape}, Labels: {np.bincount(y)}")
    
    os.makedirs('gpu_lstm', exist_ok=True)
    
    # 阶段配额与超时分配
    coarse_trials = int(args.coarse_trials)
    if coarse_trials >= args.n_trials:
        adjusted = max(1, args.n_trials // 2)
        print(f"coarse_trials={coarse_trials} >= n_trials={args.n_trials}，自动调整为 {adjusted}")
        coarse_trials = adjusted
    fine_trials = max(1, args.n_trials - coarse_trials)
    coarse_timeout = int(args.timeout * 0.4) if args.timeout else None
    fine_timeout = (args.timeout - coarse_timeout) if args.timeout else None
    
    # ==================== 阶段1：随机粗搜索 ====================
    print(f"Starting random coarse search with {coarse_trials} trials...")
    study_coarse = optuna.create_study(
        direction='maximize',
        study_name=args.study_name + "_coarse",
        sampler=RandomSampler()
    )
    t0 = time.time()
    study_coarse.optimize(
        objective,
        n_trials=coarse_trials,
        timeout=coarse_timeout,
        show_progress_bar=True
    )
    coarse_time = time.time() - t0
    print(f"Coarse search done. Trials: {len(study_coarse.trials)}, Best AUC: {study_coarse.best_value:.4f}")
    
    # 保存粗搜索结果
    try:
        coarse_df = study_coarse.trials_dataframe()
        coarse_df['stage'] = 'coarse'
        coarse_df.to_csv('gpu_lstm/lstm_coarse_optimization_trials.csv', index=False)
        with open('gpu_lstm/lstm_coarse_best_params.json', 'w') as f:
            json.dump({**study_coarse.best_params, 'best_auc': study_coarse.best_value,
                       'stage': 'coarse', 'time_sec': coarse_time,
                       'trials': len(study_coarse.trials)}, f, indent=2)
    except Exception as e:
        print(f"粗搜索结果保存失败: {e}")
    
    # ==================== 阶段2：贝叶斯精细搜索 ====================
    print(f"Starting Bayesian fine search with {fine_trials} trials...")
    study = optuna.create_study(
        direction='maximize',
        study_name=args.study_name,
        sampler=TPESampler(seed=args.seed),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=20)
    )
    # 用粗搜最优参数作为先验队列
    try:
        study.enqueue_trial(study_coarse.best_params)
    except Exception as e:
        print(f"入队粗搜最优参数失败（忽略，不影响优化）: {e}")
    t1 = time.time()
    study.optimize(
        objective,
        n_trials=fine_trials,
        timeout=fine_timeout,
        show_progress_bar=True
    )
    fine_time = time.time() - t1
    optimization_time = coarse_time + fine_time
    
    # ==================== 结果保存和分析 ====================
    print(f"\n=== LSTM两阶段优化结果 ===")
    print(f"总优化时间: {optimization_time:.2f} 秒 (粗搜 {coarse_time:.2f}s + 精搜 {fine_time:.2f}s)")
    print(f"粗搜完成试验数: {len(study_coarse.trials)} | 精搜完成试验数: {len(study.trials)}")
    print(f"精搜最佳AUC: {study.best_value:.4f} | 粗搜最佳AUC: {study_coarse.best_value:.4f}")
    
    # 选择总体最优
    if study.best_value >= study_coarse.best_value:
        overall_best_params = study.best_params
        overall_best_value = study.best_value
        overall_stage = 'fine'
    else:
        overall_best_params = study_coarse.best_params
        overall_best_value = study_coarse.best_value
        overall_stage = 'coarse'
    
    print(f"\n最佳参数（总体最优，来自{overall_stage}阶段）:")
    for key, value in overall_best_params.items():
        print(f"  {key}: {value}")
    
    # 保存最佳参数（总体最优）
    best_params = overall_best_params.copy()
    best_params['best_auc'] = overall_best_value
    best_params['optimization_time'] = optimization_time
    best_params['n_trials_total'] = args.n_trials
    best_params['coarse_trials'] = coarse_trials
    best_params['fine_trials'] = fine_trials
    best_params['model_type'] = 'LSTM'
    best_params['optimization_method'] = 'Random+Bayesian_2Stage'
    best_params['scheduler_type'] = args.scheduler_type
    best_params['best_stage'] = overall_stage
    
    with open('gpu_lstm/lstm_best_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    
    # 合并试验历史（两阶段）
    try:
        fine_df = study.trials_dataframe()
        fine_df['stage'] = 'fine'
        df_all = pd.concat([coarse_df, fine_df], ignore_index=True)
        df_all.to_csv('gpu_lstm/lstm_optimization_trials.csv', index=False)
    except Exception as e:
        print(f"试验历史合并失败: {e}")
    
    # 参数重要性分析（基于精搜阶段）
    importance = {}
    try:
        importance = optuna.importance.get_param_importances(study)
        print(f"\n=== 参数重要性分析（Bayes阶段） ===")
        for param, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            print(f"  {param}: {imp:.4f}")
        
        importance_df = pd.DataFrame([
            {'parameter': param, 'importance': imp} 
            for param, imp in importance.items()
        ]).sort_values('importance', ascending=False)
        importance_df.to_csv('gpu_lstm/lstm_param_importance.csv', index=False)
        
    except Exception as e:
        print(f"参数重要性分析失败: {e}")
    
    # 整合参数报告：最优值 + 搜索范围 + 重要性（Bayes阶段）
    try:
        dist_lookup = {}
        try:
            for k, dist in study.best_trial.distributions.items():
                dist_lookup[k] = dist
        except Exception:
            pass
        for t in study.trials:
            dists = getattr(t, 'distributions', {})
            for k, dist in dists.items():
                if k not in dist_lookup:
                    dist_lookup[k] = dist
        
        def format_range(dist):
            if dist is None:
                return ''
            try:
                choices = getattr(dist, 'choices', None)
                if choices is not None:
                    return '[' + ', '.join(map(lambda x: str(x), choices)) + ']'
                low = getattr(dist, 'low', None)
                high = getattr(dist, 'high', None)
                step = getattr(dist, 'step', None)
                log = getattr(dist, 'log', False)
                rng = ''
                if low is not None and high is not None:
                    rng = f"{low}-{high}"
                if step not in (None, 0):
                    rng += f" step={step}"
                if log:
                    rng += " (log)"
                return rng or str(dist)
            except Exception:
                return str(dist)
        
        params_union = set(study.best_params.keys()) | set(importance.keys()) | set(dist_lookup.keys())
        rows = []
        for p in sorted(params_union):
            rows.append({
                'parameter': p,
                'best_value': study.best_params.get(p, None),
                'search_range': format_range(dist_lookup.get(p, None)),
                'importance': float(importance.get(p, 0.0))
            })
        summary_df = pd.DataFrame(rows)
        summary_df.to_csv('gpu_lstm/lstm_param_summary.csv', index=False)
        print('参数整合报告已保存 -> gpu_lstm/lstm_param_summary.csv')
    except Exception as e:
        print(f"参数整合报告生成失败: {e}")
    
    # 生成可视化（基于Bayes阶段）
    try:
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 优化历史
        trial_values = [t.value for t in study.trials if t.value is not None]
        axes[0, 0].plot(trial_values)
        axes[0, 0].set_title('LSTM两阶段优化历史（Bayes阶段）')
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
        
        # 学习率分布
        lr_values = [t.params.get('learning_rate') for t in study.trials 
                    if t.params.get('learning_rate') is not None]
        if lr_values:
            axes[0, 2].hist(lr_values, bins=20, alpha=0.7, color='skyblue')
            axes[0, 2].set_title('学习率分布')
            axes[0, 2].set_xlabel('学习率')
            axes[0, 2].set_ylabel('频次')
            axes[0, 2].set_xscale('log')
        
        # 序列长度分布
        seq_values = [t.params.get('seq_len') for t in study.trials 
                     if t.params.get('seq_len') is not None]
        if seq_values:
            axes[1, 0].hist(seq_values, bins=15, alpha=0.7, color='lightgreen')
            axes[1, 0].set_title('序列长度分布')
            axes[1, 0].set_xlabel('序列长度')
            axes[1, 0].set_ylabel('频次')
        
        # 隐藏层大小分布
        hidden_values = [t.params.get('hidden_size') for t in study.trials 
                        if t.params.get('hidden_size') is not None]
        if hidden_values:
            axes[1, 1].hist(hidden_values, bins=10, alpha=0.7, color='orange')
            axes[1, 1].set_title('隐藏层大小分布')
            axes[1, 1].set_xlabel('隐藏层大小')
            axes[1, 1].set_ylabel('频次')
        
        # 学习率vs AUC散点图
        if lr_values and trial_values:
            lr_auc_pairs = [(t.params.get('learning_rate'), t.value) 
                           for t in study.trials 
                           if t.params.get('learning_rate') is not None and t.value is not None]
            if lr_auc_pairs:
                lrs, aucs = zip(*lr_auc_pairs)
                axes[1, 2].scatter(lrs, aucs, alpha=0.6, color='red')
                axes[1, 2].set_title('学习率 vs AUC')
                axes[1, 2].set_xlabel('学习率')
                axes[1, 2].set_ylabel('AUC')
                axes[1, 2].set_xscale('log')
        
        # 关键参数调优曲线（Bayes阶段）
        try:
            fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10))
            pairs = {
                'learning_rate': [],
                'seq_len': [],
                'hidden_size': [],
                'dropout': [],
                'weight_decay': [],
                'batch_size': []
            }
            for t in study.trials:
                if t.value is None:
                    continue
                for p in pairs.keys():
                    v = t.params.get(p)
                    if v is not None:
                        pairs[p].append((v, t.value))
            # 绘制散点/均值曲线
            def draw_curve(ax, name, data, xlog=False):
                if not data:
                    ax.text(0.5, 0.5, f'无{name}数据', ha='center', va='center')
                    ax.set_title(f'{name} vs AUC')
                    return
                xs, ys = zip(*data)
                ax.scatter(xs, ys, alpha=0.5)
                try:
                    df = pd.DataFrame({'x': xs, 'y': ys})
                    if df['x'].dtype.kind in 'if':
                        df['bin'] = pd.cut(df['x'], bins=10, labels=False, duplicates='drop')
                        mean_df = df.groupby('bin').agg({'x':'mean','y':'mean'}).dropna()
                        ax.plot(mean_df['x'], mean_df['y'], color='red', linewidth=2)
                    else:
                        mean_df = df.groupby('x').agg({'y':'mean'}).reset_index()
                        ax.plot(mean_df['x'], mean_df['y'], color='red', linewidth=2)
                    ax.set_title(f'{name} vs AUC')
                    ax.set_xlabel(name)
                    ax.set_ylabel('AUC')
                    if xlog:
                        ax.set_xscale('log')
                except Exception:
                    ax.set_title(f'{name} vs AUC')
            draw_curve(axes2[0,0], 'learning_rate', pairs['learning_rate'], xlog=True)
            draw_curve(axes2[0,1], 'seq_len', pairs['seq_len'])
            draw_curve(axes2[0,2], 'hidden_size', pairs['hidden_size'])
            draw_curve(axes2[1,0], 'dropout', pairs['dropout'])
            draw_curve(axes2[1,1], 'weight_decay', pairs['weight_decay'], xlog=True)
            draw_curve(axes2[1,2], 'batch_size', pairs['batch_size'])
            plt.tight_layout()
            plt.savefig('gpu_lstm/lstm_param_tuning_curves.png', dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f'关键参数调优曲线生成失败: {e}')
        
        plt.tight_layout()
        plt.savefig('gpu_lstm/lstm_optimization_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"可视化生成失败: {e}")
    
    print(f"\n结果已保存到:")
    print(f"  - 最佳参数: gpu_lstm/lstm_best_params.json")
    print(f"  - 所有试验: gpu_lstm/lstm_optimization_trials.csv")
    print(f"  - 参数重要性: gpu_lstm/lstm_param_importance.csv")
    print(f"  - 可视化分析: gpu_lstm/lstm_optimization_analysis.png")
    
    # 推荐的训练命令（使用总体最优参数）
    print(f"\n=== 推荐的训练命令 ===")
    cmd_parts = ["python 10_lstm_train.py"]
    for key, value in overall_best_params.items():
        if key == 'seq_len':
            cmd_parts.append(f"--seq_len {value}")
        elif key == 'hidden_size':
            cmd_parts.append(f"--hidden {value}")
        elif key == 'num_layers':
            cmd_parts.append(f"--layers {value}")
        elif key == 'learning_rate':
            cmd_parts.append(f"--lr {value}")
        elif key == 'batch_size':
            cmd_parts.append(f"--batch {value}")
        elif key == 'dropout':
            cmd_parts.append(f"--dropout {value}")
        elif key == 'weight_decay':
            cmd_parts.append(f"--weight_decay {value}")
        elif key == 'keep_ratio':
            cmd_parts.append(f"--keep_ratio {value}")
    # 追加：与10_lstm_train保持一致的运行参数
    cmd_parts.append(f"--epochs {args.max_epochs}")
    cmd_parts.append(f"--patience {args.patience}")
    if args.amp:
        cmd_parts.append("--amp")
    cmd_parts.append(f"--num_workers {args.num_workers}")
    if args.pin_memory:
        cmd_parts.append("--pin_memory")
    if args.persistent_workers and args.num_workers > 0:
        cmd_parts.append("--persistent_workers")
    # 综合评分S权重
    cmd_parts.append(f"--score_w1 {args.score_w1}")
    cmd_parts.append(f"--score_w2 {args.score_w2}")
    cmd_parts.append(f"--score_w3 {args.score_w3}")
    cmd_parts.append(f"--score_w4 {args.score_w4}")
    # 类别比例pos_weight
    if args.class_ratio is not None:
        cmd_parts.append(f"--class_ratio {args.class_ratio}")
    print(" ".join(cmd_parts))
    
    print(f"\n=== LSTM两阶段优化完成 ===")
    print(f"最佳配置已找到，AUC: {overall_best_value:.4f}（{overall_stage}阶段）")
    print(f"优化方法: 随机+贝叶斯两阶段（Optuna Random + TPE）")
    print(f"学习率调度器: {args.scheduler_type}")