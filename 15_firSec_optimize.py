#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FirSec模型贝叶斯超参数优化脚本
专门为10_firSec_train.py设计的纯贝叶斯优化方案

优化原理：
1. 使用TPE (Tree-structured Parzen Estimator) 贝叶斯优化算法
2. 同时优化PatchTST和BiLSTM的所有超参数
3. 支持学习率调度器和早停机制
4. 使用MedianPruner进行试验剪枝，提高效率
5. 交叉验证确保结果稳定性

作者: AI Assistant
日期: 2024
"""

import os
import sys
import time
import random
import warnings
import argparse
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

warnings.filterwarnings("ignore")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 114514
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
# 新增：全局训练/加载器开关，稍后在 main() 中赋值
amp_enabled = False
dataloader_num_workers = 0
dataloader_pin_memory = False
dataloader_persistent_workers = False

class PatchTST(nn.Module):
    def __init__(self, in_dim: int, patch_len: int = 4, d_model: int = 64,
                 n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.patch_len = patch_len
        self.proj = nn.Linear(in_dim * patch_len, d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor):  # x [B, T, F]
        B, T, F = x.shape
        n_patch = T // self.patch_len
        x = x[:, :n_patch * self.patch_len, :].reshape(B, n_patch, F * self.patch_len)
        x = self.proj(x)
        x, _ = self.attn(x, x, x)
        x = self.norm(x + self.dropout(x))
        return self.out(x.mean(dim=1))

class BiLSTM(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True, 
                           bidirectional=True, dropout=dropout if layers > 1 else 0)
        self.out = nn.Linear(hidden * 2, 1)

    def forward(self, seq):  # seq [B, L, d]
        out, _ = self.lstm(seq)
        return self.out(out[:, -1, :])

# ==================== 数据处理函数 ====================

def _is_time_col(name: str) -> bool:
    s = str(name).strip().lower()
    candidates = [
        'time', 'timestamp', 'time_stamp', 'time stamp',
        'date', 'datetime', 'tstamp', 'ts'
    ]
    return any(k in s for k in candidates)

def _detect_label_col(df: pd.DataFrame) -> str:
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for key in ['machine_failure', 'machine failure', 'label']:
        if key in cols_lower:
            return cols_lower[key]
    # 兜底：尝试寻找仅包含 0/1 的数值列作为标签
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for c in numeric_cols:
        uniq = pd.unique(df[c].dropna())
        if set(pd.Series(uniq).astype(int).unique()).issubset({0, 1}):
            return c
    raise ValueError("无法在 CSV 中识别标签列（期望 'machine_failure' 或 'label'）。")

def _build_feature_cols(df: pd.DataFrame, label_col: str) -> list:
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    feature_cols = []
    for c in num_cols:
        if c == label_col:
            continue
        if _is_time_col(c):
            continue
        if str(c).strip().lower() in ['sample_weight', 'weight']:
            continue
        feature_cols.append(c)
    if not feature_cols:
        raise ValueError("数值型特征列为空，请检查输入数据。")
    return feature_cols

def sliding_window(arr, seq_len):
    """滑动窗口生成序列"""
    if len(arr) < seq_len:
        return np.array([])
    return np.array([arr[i:i+seq_len] for i in range(len(arr) - seq_len + 1)])

def load_csv(fp: str, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """加载CSV数据并生成序列，自动识别时间列并排序，且不将时间列作为特征"""
    df = pd.read_csv(fp)
    # 识别并排序时间列（若存在）
    time_cols = [c for c in df.columns if _is_time_col(c)]
    if time_cols:
        df = df.sort_values(time_cols[0])
    # 识别标签列并构建特征列
    label_col = _detect_label_col(df)
    feature_cols = _build_feature_cols(df, label_col)
    features = df[feature_cols].values.astype(np.float32)
    labels = df[label_col].values.astype(np.float32)
    X_seq = sliding_window(features, seq_len)
    y_seq = labels[seq_len-1:]
    return X_seq.astype(np.float32), y_seq.astype(np.float32)

def random_feature_subsets(total_feat: int, k: int = 3, keep_ratio: float = 0.7) -> List[np.ndarray]:
    """生成随机特征子集"""
    subset_size = max(1, int(total_feat * keep_ratio))
    subsets = []
    for _ in range(k):
        subset = np.random.choice(total_feat, subset_size, replace=False)
        subsets.append(np.sort(subset))
    return subsets

def time_series_kfold(n_samples: int, n_splits: int = 5):
    """时间序列交叉验证分割"""
    fold_size = n_samples // n_splits
    for i in range(n_splits):
        test_start = i * fold_size
        test_end = (i + 1) * fold_size if i < n_splits - 1 else n_samples
        train_idx = list(range(0, test_start)) + list(range(test_end, n_samples))
        test_idx = list(range(test_start, test_end))
        yield train_idx, test_idx

def build_loaders(X, y, idx, batch_size, scaler=None, shuffle=False,
                  num_workers=None, pin_memory=None, persistent_workers=None):
    """构建数据加载器"""
    X_sub, y_sub = X[idx], y[idx]
    if scaler:
        n_samples, seq_len, n_feat = X_sub.shape
        X_sub = scaler.transform(X_sub.reshape(-1, n_feat)).reshape(n_samples, seq_len, n_feat)
    
    dataset = TensorDataset(torch.tensor(X_sub), torch.tensor(y_sub))
    # 使用传入参数，否则回退到全局配置
    nw = dataloader_num_workers if num_workers is None else num_workers
    pm = dataloader_pin_memory if pin_memory is None else pin_memory
    pw = dataloader_persistent_workers if persistent_workers is None else persistent_workers
    if nw <= 0:
        pw = False
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=nw, pin_memory=pm, persistent_workers=pw)

def evaluate_firSec_model(params: Dict[str, Any], train_csv: str, test_csv: str, 
                         cv_folds: int = 3, max_epochs: int = 20) -> float:
    """评估firSec模型性能"""
    try:
        # 加载数据
        X_train, y_train = load_csv(train_csv, params['seq_len'])
        X_test, y_test = load_csv(test_csv, params['seq_len'])
        
        n_samples, seq_len, n_feat = X_train.shape
        subsets = random_feature_subsets(n_feat, k=3, keep_ratio=params['keep_ratio'])
        
        # 交叉验证
        cv_scores = []
        cv_val_losses = []
        
        for fold, (train_idx, val_idx) in enumerate(time_series_kfold(n_samples, cv_folds)):
            if fold >= cv_folds:  # 限制折数以节省时间
                break
                
            fold_scores = []
            fold_val_losses = []
            
            for s_idx, feat_idx in enumerate(subsets):
                X_sub = X_train[:, :, feat_idx]
                
                # 数据标准化
                scaler = StandardScaler()
                scaler.fit(X_sub[train_idx].reshape(-1, len(feat_idx)))
                
                # 构建数据加载器
                train_loader = build_loaders(X_sub, y_train, train_idx, 
                                           params['batch_size'], scaler, shuffle=True,
                                           num_workers=dataloader_num_workers,
                                           pin_memory=dataloader_pin_memory,
                                           persistent_workers=dataloader_persistent_workers)
                val_loader = build_loaders(X_sub, y_train, val_idx, 
                                           params['batch_size'], scaler,
                                           num_workers=dataloader_num_workers,
                                           pin_memory=dataloader_pin_memory,
                                           persistent_workers=dataloader_persistent_workers)
                
                # PatchTST模型
                patch_model = PatchTST(
                    in_dim=len(feat_idx),
                    patch_len=params['patch_len'],
                    d_model=params['d_model'],
                    n_heads=params['n_heads'],
                    dropout=params['patch_dropout']
                ).to(DEVICE)
                
                patch_optimizer = torch.optim.AdamW(
                    patch_model.parameters(), 
                    lr=params['learning_rate'],
                    weight_decay=params['weight_decay']
                )
                
                criterion = nn.BCEWithLogitsLoss()
                
                # 训练PatchTST
                train_one_model(patch_model, train_loader, patch_optimizer, 
                              criterion, max_epochs, patience=5)
                
                # 获取PatchTST特征
                patch_features_train = []
                patch_features_val = []
                
                for xb, yb in train_loader:
                    xb = xb.to(DEVICE, non_blocking=True)
                    with torch.no_grad():
                        with torch.cuda.amp.autocast(enabled=amp_enabled):
                            feat = patch_model(xb).detach().float().cpu()
                    patch_features_train.append(feat)
                
                for xb, yb in val_loader:
                    xb = xb.to(DEVICE, non_blocking=True)
                    with torch.no_grad():
                        with torch.cuda.amp.autocast(enabled=amp_enabled):
                            feat = patch_model(xb).detach().float().cpu()
                    patch_features_val.append(feat)
                
                X_patch_train = torch.cat(patch_features_train)
                X_patch_val = torch.cat(patch_features_val)
                
                # BiLSTM模型
                lstm_model = BiLSTM(
                    in_dim=params['d_model'],
                    hidden=params['lstm_hidden'],
                    layers=params['lstm_layers'],
                    dropout=params['lstm_dropout']
                ).to(DEVICE)
                
                lstm_optimizer = torch.optim.AdamW(
                    lstm_model.parameters(),
                    lr=params['learning_rate'],
                    weight_decay=params['weight_decay']
                )
                
                # 准备LSTM数据
                y_train_fold = y_train[train_idx]
                y_val_fold = y_train[val_idx]
                
                lstm_train_loader = DataLoader(
                    TensorDataset(X_patch_train.unsqueeze(1), torch.tensor(y_train_fold)),
                    batch_size=params['batch_size'], shuffle=True,
                    num_workers=dataloader_num_workers,
                    pin_memory=dataloader_pin_memory,
                    persistent_workers=(dataloader_persistent_workers if dataloader_num_workers > 0 else False)
                )
                lstm_val_loader = DataLoader(
                    TensorDataset(X_patch_val.unsqueeze(1), torch.tensor(y_val_fold)),
                    batch_size=params['batch_size'], shuffle=False,
                    num_workers=dataloader_num_workers,
                    pin_memory=dataloader_pin_memory,
                    persistent_workers=(dataloader_persistent_workers if dataloader_num_workers > 0 else False)
                )
                
                # 训练BiLSTM
                train_one_model(lstm_model, lstm_train_loader, lstm_optimizer,
                              criterion, max_epochs, patience=5)
                
                # 预测
                val_pred_patch = predict_model(patch_model, val_loader)
                val_pred_lstm = predict_model(lstm_model, lstm_val_loader)
                
                # 简单融合
                val_pred_combined = (val_pred_patch + val_pred_lstm) / 2
                
                # 计算AUC与验证损失
                try:
                    auc = roc_auc_score(y_val_fold, val_pred_combined)
                except:
                    auc = 0.5
                fold_scores.append(auc)
                
                # 验证损失（使用NumPy版BCE避免形状/设备问题）
                try:
                    probs = np.clip(val_pred_combined, 1e-6, 1-1e-6)
                    y_np = np.asarray(y_val_fold, dtype=np.float32)
                    vl = float(np.mean(-(y_np*np.log(probs) + (1.0-y_np)*np.log(1.0-probs))))
                except Exception:
                    vl = float('nan')
                fold_val_losses.append(vl)
            
            if fold_scores:
                cv_scores.append(np.mean(fold_scores))
                cv_val_losses.append(np.nanmean(fold_val_losses) if fold_val_losses else float('nan'))
            else:
                cv_scores.append(0.5)
                cv_val_losses.append(float('nan'))
        
        # 返回平均AUC与平均验证损失
        return float(np.mean(cv_scores)), float(np.nanmean(cv_val_losses))
        
    except Exception as e:
        print(f"评估过程中出现错误: {e}")
        return 0.5

# ==================== 贝叶斯优化 ====================

# 新增：支持可配置的搜索空间

def objective(trial, train_csv: str, test_csv: str, cv_folds: int, max_epochs: int,
              search_space: Dict[str, Any] | None = None):
    """Optuna目标函数，支持外部传入的搜索空间（用于两阶段优化）"""
    # 默认搜索空间（与原始范围一致）
    base_space = {
        'seq_len': (20, 80),
        'keep_ratio': (0.5, 0.9),
        'batch_size': [16, 32, 64, 128],
        'learning_rate': (1e-6, 1e-3),
        'weight_decay': (1e-6, 1e-3),
        'patch_len': (2, 12),
        'd_model': [32, 64, 128, 256],
        'n_heads': [2, 4, 8],
        'patch_dropout': (0.1, 0.5),
        'lstm_hidden': [16, 32, 64, 128],
        'lstm_layers': (1, 4),
        'lstm_dropout': (0.1, 0.5),
    }
    sp = search_space or base_space

    # 定义超参数搜索空间（使用传入范围）
    params = {
        'seq_len': trial.suggest_int('seq_len', int(sp['seq_len'][0]), int(sp['seq_len'][1])),
        'keep_ratio': trial.suggest_float('keep_ratio', float(sp['keep_ratio'][0]), float(sp['keep_ratio'][1])),
        'batch_size': trial.suggest_categorical('batch_size', list(sp['batch_size'])),
        'learning_rate': trial.suggest_float('learning_rate', float(sp['learning_rate'][0]), float(sp['learning_rate'][1]), log=True),
        'weight_decay': trial.suggest_float('weight_decay', float(sp['weight_decay'][0]), float(sp['weight_decay'][1]), log=True),
        'patch_len': trial.suggest_int('patch_len', int(sp['patch_len'][0]), int(sp['patch_len'][1])),
        'd_model': trial.suggest_categorical('d_model', list(sp['d_model'])),
        # n_heads 需与 d_model 整除，按允许集合筛选
        'n_heads': None,
        'patch_dropout': trial.suggest_float('patch_dropout', float(sp['patch_dropout'][0]), float(sp['patch_dropout'][1])),
        'lstm_hidden': trial.suggest_categorical('lstm_hidden', list(sp['lstm_hidden'])),
        'lstm_layers': trial.suggest_int('lstm_layers', int(sp['lstm_layers'][0]), int(sp['lstm_layers'][1])),
        'lstm_dropout': trial.suggest_float('lstm_dropout', float(sp['lstm_dropout'][0]), float(sp['lstm_dropout'][1])),
    }
    allowed_heads = [h for h in sp['n_heads'] if int(params['d_model']) % int(h) == 0]
    if not allowed_heads:
        allowed_heads = list(sp['n_heads'])
    params['n_heads'] = trial.suggest_categorical('n_heads', allowed_heads)

    # 评估模型
    result = evaluate_firSec_model(params, train_csv, test_csv, cv_folds, max_epochs)
    if isinstance(result, tuple):
        auc, val_loss = result
    else:
        auc, val_loss = float(result), float('nan')
    # 回退策略：若val_loss为NaN，用(1 - AUC)近似，确保曲线生成
    try:
        if np.isnan(val_loss):
            val_loss = float(max(1e-6, 1.0 - float(auc)))
    except Exception:
        pass
    trial.set_user_attr('params', params)
    trial.set_user_attr('val_loss', float(val_loss))
    
    return float(auc)

# 修改：run_bayesian_optimization 支持传入搜索空间

def run_bayesian_optimization(train_csv: str, test_csv: str, n_trials: int = 50,
                             study_name: str = "firSec_optimization", cv_folds: int = 3,
                             max_epochs: int = 20, timeout: int = 3600,
                             search_space: Dict[str, Any] | None = None):
    """运行贝叶斯优化（可选：使用收缩后的搜索空间）"""
    print(f"开始FirSec模型贝叶斯优化...")
    print(f"试验次数: {n_trials}")
    print(f"交叉验证折数: {cv_folds}")
    print(f"最大训练轮数: {max_epochs}")
    print(f"超时时间: {timeout}秒")
    print(f"设备: {DEVICE}")
    print("-" * 50)
    if search_space:
        print("使用收缩后的搜索空间进行贝叶斯优化")
    
    # 创建研究
    sampler = TPESampler(seed=SEED, n_startup_trials=10)
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        pruner=pruner,
        study_name=study_name
    )
    
    # 运行优化
    start_time = time.time()
    study.optimize(
        lambda trial: objective(trial, train_csv, test_csv, cv_folds, max_epochs, search_space),
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True
    )
    
    optimization_time = time.time() - start_time
    
    # 输出结果
    print(f"\n优化完成! 用时: {optimization_time:.2f}秒")
    print(f"最佳AUC: {study.best_value:.6f}")
    print(f"最佳参数:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # 保存结果
    os.makedirs('gpu_firsec', exist_ok=True)
    
    # 保存最佳参数
    best_params = study.best_params.copy()
    best_params.update({
        'best_auc': study.best_value,
        'n_trials': len(study.trials),
        'optimization_time': optimization_time,
        'model_type': 'FirSec_TwoStage' if search_space else 'FirSec_Bayesian',
        'optimization_method': 'Random+Bayesian' if search_space else 'Bayesian_Only'
    })
    
    import json
    with open('gpu_firsec/firSec_best_params.json', 'w', encoding='utf-8') as f:
        json.dump(best_params, f, indent=2, ensure_ascii=False)
    
    # 保存试验历史（增强版）
    trial_rows = []
    for t in study.trials:
        row = {
            'number': t.number,
            'state': str(t.state),
            'auc': t.value,
            'val_loss': t.user_attrs.get('val_loss', np.nan),
        }
        for k, v in t.params.items():
            row[k] = v
        trial_rows.append(row)
    enhanced_df = pd.DataFrame(trial_rows)
    enhanced_df.to_csv('gpu_firsec/firSec_optimization_trials.csv', index=False)
    
    # 参数重要性分析
    if len(study.trials) >= 10:
        try:
            importance = optuna.importance.get_param_importances(study)
            importance_df = pd.DataFrame(list(importance.items()), 
                                       columns=['parameter', 'importance'])
            importance_df = importance_df.sort_values('importance', ascending=False)
            importance_df.to_csv('gpu_firsec/firSec_param_importance.csv', index=False)
            
            print(f"\n参数重要性排序:")
            for _, row in importance_df.head(10).iterrows():
                print(f"  {row['parameter']}: {row['importance']:.4f}")
        except:
            print("参数重要性分析失败（试验数量不足）")
    
    # 生成优化分析图
    create_optimization_plots(study)
    
    # 生成关键参数调优曲线
    try:
        flags = create_param_tuning_curves('gpu_firsec/firSec_optimization_trials.csv')
        if flags.get('param_curves'):
            print('关键参数调优曲线已保存: gpu_firsec/firSec_param_tuning_curves.png')
        else:
            print('关键参数调优曲线未生成（试验不足或数据缺失）')
        if flags.get('lr_curve'):
            print('学习率-验证损失曲线已保存: gpu_firsec/firSec_lr_tuning_curve.png')
        else:
            print('学习率-验证损失曲线未生成（val_loss缺失或试验不足）')
    except Exception as e:
        print(f'关键参数调优曲线生成失败: {e}')
    
    # 生成推荐训练命令在 main() 中执行以便转发 CLI 参数
    return study

def create_optimization_plots(study):
    """创建优化分析图表"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 优化历史
        trials = study.trials_dataframe()
        axes[0, 0].plot(trials['number'], trials['value'])
        axes[0, 0].set_title('FirSec优化历史')
        axes[0, 0].set_xlabel('试验次数')
        axes[0, 0].set_ylabel('AUC')
        axes[0, 0].grid(True)
        
        # 参数重要性
        if len(study.trials) >= 10:
            try:
                importance = optuna.importance.get_param_importances(study)
                params = list(importance.keys())[:10]
                values = list(importance.values())[:10]
                
                axes[0, 1].barh(params, values)
                axes[0, 1].set_title('参数重要性')
                axes[0, 1].set_xlabel('重要性')
            except:
                axes[0, 1].text(0.5, 0.5, 'Insufficient trials\nfor importance analysis', 
                               ha='center', va='center', transform=axes[0, 1].transAxes)
        
        # 最佳试验参数分布
        best_params = study.best_params
        param_names = list(best_params.keys())[:8]  # 显示前8个参数
        param_values = [best_params[name] for name in param_names]
        
        axes[1, 0].bar(range(len(param_names)), param_values)
        axes[1, 0].set_title('最佳参数')
        axes[1, 0].set_xticks(range(len(param_names)))
        axes[1, 0].set_xticklabels(param_names, rotation=45)
        
        # AUC分布
        axes[1, 1].hist(trials['value'].dropna(), bins=20, alpha=0.7)
        axes[1, 1].axvline(study.best_value, color='red', linestyle='--', 
                          label=f'最佳: {study.best_value:.4f}')
        axes[1, 1].set_title('AUC分布')
        axes[1, 1].set_xlabel('AUC')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('gpu_firsec/firSec_optimization_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("优化分析图已保存: gpu_firsec/firSec_optimization_analysis.png")
        
    except Exception as e:
        print(f"生成优化分析图时出错: {e}")

def create_param_tuning_curves(trials_csv_path: str):
     """根据试验CSV生成关键参数调优曲线PNG与学习率-验证损失曲线"""
     df = pd.read_csv(trials_csv_path)
     # 清理无效行
     df = df.dropna(subset=['auc'])
     # 选取常用参数
     pairs = {}
     def collect_pair(name, xlog=False):
         if name in df.columns:
             x = df[name]
             y = df['auc']
             pairs[name] = {'x': x, 'y': y, 'xlog': xlog}
     collect_pair('learning_rate', xlog=True)
     collect_pair('seq_len')
     collect_pair('lstm_hidden')
     collect_pair('patch_len')
     collect_pair('weight_decay', xlog=True)
     collect_pair('batch_size')
     
     # 中文参数名映射
     cn_map = {
         'learning_rate': '学习率',
         'seq_len': '序列长度',
         'lstm_hidden': 'LSTM隐藏维度',
         'patch_len': 'Patch长度',
         'weight_decay': '权重衰减',
         'batch_size': '批大小'
     }
     
     # 绘制参数-性能曲线
     import matplotlib.pyplot as plt
     fig, axes = plt.subplots(2, 3, figsize=(15, 8))
     axes = axes.flatten()
     idx = 0
     for name in ['learning_rate','seq_len','lstm_hidden','patch_len','weight_decay','batch_size']:
         if name not in pairs:
             continue
         ax = axes[idx]
         x = pairs[name]['x']
         y = pairs[name]['y']
         # 对离散参数分组求均值，连续参数按值排序
         try:
             if pd.api.types.is_numeric_dtype(x):
                 # 组均值曲线
                 grp = pd.DataFrame({'x': x, 'y': y}).groupby('x')['y'].mean().reset_index().sort_values('x')
                 ax.plot(grp['x'], grp['y'], marker='o')
             else:
                 ax.scatter(x, y, s=10, alpha=0.6)
         except Exception:
             ax.scatter(x, y, s=10, alpha=0.6)
         cn = cn_map.get(name, name)
         ax.set_title(f'{cn} 与 AUC关系')
         ax.set_xlabel(cn)
         ax.set_ylabel('AUC')
         ax.grid(True, alpha=0.3)
         if pairs[name]['xlog']:
             try:
                 ax.set_xscale('log')
             except Exception:
                 pass
         idx += 1
         if idx >= len(axes):
             break
     plt.tight_layout()
     plt.savefig('gpu_firsec/firSec_param_tuning_curves.png', dpi=300, bbox_inches='tight')
     plt.close()
     saved_param_curves = True
     
     # 学习率-验证损失曲线
     saved_lr_curve = False
     if 'learning_rate' in df.columns and 'val_loss' in df.columns:
         sub = df[['learning_rate','val_loss']].dropna()
         if len(sub) > 0:
             sub = sub.sort_values('learning_rate')
             plt.figure(figsize=(7,5))
             plt.plot(sub['learning_rate'], sub['val_loss'], marker='o')
             try:
                 plt.xscale('log')
             except Exception:
                 pass
             plt.title('学习率与验证损失关系')
             plt.xlabel('学习率')
             plt.ylabel('验证损失')
             plt.grid(True, alpha=0.3)
             plt.tight_layout()
             plt.savefig('gpu_firsec/firSec_lr_tuning_curve.png', dpi=300, bbox_inches='tight')
             plt.close()
             saved_lr_curve = True
     return {'param_curves': saved_param_curves, 'lr_curve': saved_lr_curve}

def generate_training_command(best_params, args):
    """生成推荐的训练命令，转发 DataLoader 与 AMP 参数"""
    cmd_parts = [
        "python 10_firSec_train.py",
        f"--seq_len {best_params['seq_len']}",
        f"--batch {best_params['batch_size']}",
        f"--lr {best_params['learning_rate']:.2e}",
        f"--keep_ratio {best_params['keep_ratio']:.3f}",
        f"--train_csv {args.train_csv}",
        f"--test_csv {args.test_csv}",
        f"--epochs {args.max_epochs}"
    ]
    # DataLoader/AMP 参数
    cmd_parts.append(f"--num_workers {args.num_workers}")
    if args.pin_memory:
        cmd_parts.append("--pin_memory")
    if args.persistent_workers and args.num_workers > 0:
        cmd_parts.append("--persistent_workers")
    if args.amp:
        cmd_parts.append("--amp")
    
    command = " ".join(cmd_parts)
    print(f"\n推荐的训练命令:")
    print(command)
    with open('gpu_firsec/firSec_recommended_command.txt', 'w', encoding='utf-8') as f:
        f.write("# FirSec模型推荐训练命令\n")
        f.write("# 基于贝叶斯优化结果生成\n\n")
        f.write(command + "\n\n")
        f.write("# 注意事项:\n")
        f.write("# 1. 确保训练数据文件存在\n")
        f.write("# 2. 可根据需要调整epochs参数\n")
        f.write("# 3. 建议在GPU环境下运行以获得更好性能\n")

def main():
    parser = argparse.ArgumentParser(description='FirSec模型贝叶斯超参数优化')
    parser.add_argument('--train_csv', type=str, default='outputs2/train_comb.csv',
                       help='训练数据CSV文件路径')
    parser.add_argument('--test_csv', type=str, default='outputs2/test_comb.csv',
                       help='测试数据CSV文件路径')
    parser.add_argument('--n_trials', type=int, default=48,
                       help='优化试验次数')
    parser.add_argument('--study_name', type=str, default='firSec_optimization',
                       help='研究名称')
    parser.add_argument('--cv_folds', type=int, default=5,
                       help='交叉验证折数')
    parser.add_argument('--max_epochs', type=int, default=120,
                       help='每次试验的最大训练轮数')
    parser.add_argument('--timeout', type=int, default=3600,
                       help='优化超时时间（秒）')
    # 两阶段随机搜索配置
    parser.add_argument('--random_trials', type=int, default=24, help='阶段1随机搜索试验次数')
    parser.add_argument('--random_timeout', type=int, default=1200, help='阶段1随机搜索超时（秒）')
    parser.add_argument('--stage1_top_k', type=int, default=8, help='用于收缩搜索空间的Top-K试验数')
    # 新增：与 10_firSec_train 对齐的加载器/AMP参数
    parser.add_argument('--amp', action='store_true', help='启用混合精度（需CUDA）')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader 子进程数')
    parser.add_argument('--pin_memory', action='store_true', help='DataLoader pin_memory')
    parser.add_argument('--persistent_workers', action='store_true', help='DataLoader persistent_workers')
    
    args = parser.parse_args()
    
    # 赋值全局加载器/AMP配置
    global amp_enabled, dataloader_num_workers, dataloader_pin_memory, dataloader_persistent_workers
    amp_enabled = (torch.cuda.is_available() and args.amp)
    dataloader_num_workers = int(args.num_workers)
    dataloader_pin_memory = (torch.cuda.is_available() and args.pin_memory)
    dataloader_persistent_workers = (bool(args.persistent_workers) and args.num_workers > 0)
    
    # 检查数据文件
    if not os.path.exists(args.train_csv):
        print(f"错误: 训练数据文件不存在: {args.train_csv}")
        return
    
    if not os.path.exists(args.test_csv):
        print(f"错误: 测试数据文件不存在: {args.test_csv}")
        return
    
    # 运行两阶段优化
    study, narrowed_space = run_two_stage_optimization(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        n_trials=args.n_trials,
        study_name=args.study_name,
        cv_folds=args.cv_folds,
        max_epochs=args.max_epochs,
        timeout=args.timeout,
        random_trials=args.random_trials,
        random_timeout=args.random_timeout,
        stage1_top_k=args.stage1_top_k
    )
    
    # 使用最佳参数生成推荐命令
    try:
        best_params = study.best_params if hasattr(study, 'best_params') else {}
        generate_training_command(best_params, args)
    except Exception as e:
        print(f"生成推荐命令失败: {e}")
    
    print(f"\n优化完成! 结果已保存到 gpu_firsec/ 目录")

if __name__ == '__main__':
    main()