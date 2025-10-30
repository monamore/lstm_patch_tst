#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15_comb2_optimize.py 

冒烟测试，先找patch,再贝叶斯优化。
LSTM-PatchTST混合模型分阶段超参数调优脚本
三阶段调优策略：分支参数 → 融合参数 → 端到端优化
试验次数：80-120次

python 15_comb2_optimize.py --n_trials 48 --cv_folds 5 --max_epochs 120 --patience 12 --timeout 3600 --data .\outputs_with_fe\9_data_standard.csv

运行示例：

python 15_comb_optimize.py --n_trials 100 --study_name comb_study
"""

import argparse
import os
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.importance import get_param_importances
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ==================== 参数设置 ====================
parser = argparse.ArgumentParser(description="LSTM-PatchTST Hybrid Model Staged Optimization")
parser.add_argument('--data', type=str, default='outputs2/train_comb.csv', 
                   help='数据文件路径')
parser.add_argument('--n_trials', type=int, default=80, 
                   help='总试验次数 (推荐80-120)')
parser.add_argument('--study_name', type=str, default='comb_staged_optimization',
                   help='研究名称')
# 重复参数清理
# GPU增强：数据加载与混合精度开关
parser.add_argument('--num_workers', type=int, default=0, help='DataLoader线程数')
parser.add_argument('--pin_memory', action='store_true', help='CUDA下开启pin_memory')
parser.add_argument('--amp', action='store_true', help='启用混合精度训练')
parser.add_argument('--use_sampler', action='store_true', help='启用加权采样以平衡类别')
parser.add_argument('--class_ratio', type=float, default=0.0, help='正类采样权重（0表示自动按 neg/pos）')
parser.add_argument('--cv_folds', type=int, default=5,
                   help='交叉验证折数')
parser.add_argument('--max_epochs', type=int, default=120,
                   help='每次试验的最大训练轮数')
parser.add_argument('--patience', type=int, default=12,
                   help='早停耐心值')
parser.add_argument('--timeout', type=int, default=3600,
                   help='优化超时时间（秒）')
parser.add_argument('--coarse_trials', type=int, default=15,
                   help='每阶段随机粗搜索试验次数')
parser.add_argument('--seed', type=int, default=42,
                   help='随机种子')
parser.add_argument('--enqueue_top_k', type=int, default=3,
                   help='粗搜最优前K入队至贝叶斯阶段')
# 新增：持久化与加速选项
parser.add_argument('--storage', type=str, default='outputs/comb_study.db',
                   help='Optuna SQLite存储路径（断点续跑）')
parser.add_argument('--fast', action='store_true',
                   help='启用加速配置（更少trial、折数、epochs、timeout）')
# 新增：Patch Size与冒烟测试参数
parser.add_argument('--patch_size', type=int, default=None,
                   help='固定PatchTST的patch_size（提供则跳过patch_size冒烟与贝叶斯该项）')
parser.add_argument('--smoke_patch_sizes', type=str, default='2,4,8,16',
                   help='patch_size冒烟候选集合，逗号分隔，默认"2,4,8,16"')
parser.add_argument('--smoke_cv_folds', type=int, default=2,
                   help='patch_size冒烟测试的折数，默认2')
parser.add_argument('--smoke_epochs', type=int, default=10,
                   help='patch_size冒烟测试的训练轮数，默认10')

args = parser.parse_args()

# FAST模式：统一缩减试验与训练预算
if args.fast:
    args.n_trials = min(args.n_trials, 60)
    args.cv_folds = min(args.cv_folds, 3)
    args.max_epochs = min(args.max_epochs, 30)
    args.coarse_trials = min(args.coarse_trials, 10)
    args.timeout = min(args.timeout, 1800)
    args.patience = min(args.patience, 8)
    print(f"[FAST] 已启用加速: n_trials={args.n_trials}, cv_folds={args.cv_folds}, "
          f"max_epochs={args.max_epochs}, coarse_trials={args.coarse_trials}, "
          f"timeout={args.timeout}, patience={args.patience}")

# Optuna持久化存储URL
storage_url = f"sqlite:///{args.storage}"

np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

def print_stage_search_spaces(stage_name: str, ranges: dict):
    print(f"\n--- 参数搜索范围 [{stage_name}] ---")
    for k, v in ranges.items():
        print(f"  {k}: {v}")


def print_stage_summary(stage_name: str, ranges: dict, best_params: dict, best_auc: float, importances: dict):
    print(f"\n=== {stage_name} 总结 ===")
    print("参数搜索范围（贝叶斯优化）:")
    for k, v in ranges.items():
        print(f"  {k}: {v}")
    print("最佳参数:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print(f"最佳AUC: {best_auc:.4f}")
    if importances:
        print("参数重要性(Top):")
        for p, v in sorted(importances.items(), key=lambda x: x[1], reverse=True)[:6]:
            print(f"  {p}: {v:.4f}")
    else:
        print("参数重要性: 暂无（可能试验不足或计算失败）")


def get_stage1_ranges():
    return {
        'lstm_hidden': '[32, 64, 128, 256] (categorical)',
        'lstm_layers': 'int [1, 3]',
        'lstm_dropout': 'float [0.1, 0.5]',
        'lstm_bidirectional': '[True, False]'
    }


def get_stage2_ranges():
    return {
        'patch_size': '[3, 4, 5, 6, 8] (categorical)',
        'patch_d_model': '[32, 64, 128, 256] (categorical)',
        'patch_n_heads': '[2, 4, 8] (categorical)',
        'patch_d_ff': '[64, 128, 256, 512] (categorical)',
        'patch_layers': 'int [1, 4]',
        'patch_dropout': 'float [0.1, 0.5]'
    }


def get_stage3_ranges(best_lstm: dict, best_patch: dict):
    ld_lo = max(0.1, float(best_lstm.get('lstm_dropout', 0.2)) - 0.1)
    ld_hi = min(0.5, float(best_lstm.get('lstm_dropout', 0.2)) + 0.1)
    pd_lo = max(0.1, float(best_patch.get('patch_dropout', 0.2)) - 0.1)
    pd_hi = min(0.5, float(best_patch.get('patch_dropout', 0.2)) + 0.1)
    return {
        'seq_len': 'int [20, 60], step=5',
        'batch_size': '[32, 64, 128] (categorical)',
        'learning_rate': 'log float [1e-5, 1e-2]',
        'weight_decay': 'log float [1e-6, 1e-3]',
        'lstm_dropout': f'float [{ld_lo:.2f}, {ld_hi:.2f}]',
        'patch_dropout': f'float [{pd_lo:.2f}, {pd_hi:.2f}]',
        'fusion_dim': '[64, 128, 256, 512] (categorical)',
        'fusion_type': "['attention', 'gated', 'concat']"
    }

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
# CUDA性能优化与AMP开关
if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True
amp_enabled = (device.type == 'cuda' and getattr(args, 'amp', False))

def load_dataset(path):
    """加载数据集，并可选读取 sample_weight 列（清洗为非负、归一化）"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件 {path} 不存在")

    df = pd.read_csv(path)
    # 自动识别标签列（覆盖更多别名，最后回退到最后一列）
    label_candidates = [
        'Machine failure', 'machine_failure', 'machine failure',
        'Machine_failure', 'label', 'target'
    ]
    label_col = next((c for c in label_candidates if c in df.columns), df.columns[-1])
    drop_cols = [label_col]

    # 读取 sample_weight（若存在），并进行清洗：非数值->1；负值->取绝对值；截断并归一化到均值为1
    w = None
    if 'sample_weight' in df.columns:
        try:
            w_series = pd.to_numeric(df['sample_weight'], errors='coerce').fillna(1.0).astype(np.float32)
            w = w_series.values
            # 将权重清洗为非负并避免极端值导致发散
            np.nan_to_num(w, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
            w = np.abs(w)
            w = np.clip(w, 1e-6, 1e3)
            mean_w = float(np.mean(w)) if w.size > 0 else 1.0
            if mean_w > 0:
                w = w / mean_w
            drop_cols.append('sample_weight')
        except Exception:
            # 读取失败时忽略权重
            w = None

    X = df.drop(columns=drop_cols).values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)
    return X, y, w

# ==================== 模型组件定义 ====================
class PatchEmbedding(nn.Module):
    def __init__(self, patch_size, input_dim, d_model):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.projection = nn.Linear(patch_size * input_dim, d_model)
        
    def forward(self, x):
        batch_size, seq_len, input_dim = x.shape
        num_patches = max(1, seq_len // self.patch_size)
        effective_seq_len = num_patches * self.patch_size
        
        x = x[:, :effective_seq_len, :]
        x = x.view(batch_size, num_patches, self.patch_size * input_dim)
        x = self.projection(x)
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch_size, seq_len, d_model = x.shape
        
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        
        output = self.w_o(attn_output)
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
        attn_output = self.attention(x)
        x = self.norm1(x + self.dropout(attn_output))
        
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x

class LSTMBranch(nn.Module):
    def __init__(self, input_dim, hidden_size, num_layers, dropout, bidirectional=True):
        super(LSTMBranch, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        self.output_dim = hidden_size * (2 if bidirectional else 1)
        
    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        return lstm_out

class PatchTSTBranch(nn.Module):
    def __init__(self, input_dim, seq_len, patch_size, d_model, n_heads, 
                 d_ff, num_layers, dropout):
        super(PatchTSTBranch, self).__init__()
        
        self.patch_embedding = PatchEmbedding(patch_size, input_dim, d_model)
        
        num_patches = max(1, seq_len // patch_size)
        self.pos_encoding = nn.Parameter(torch.randn(1, num_patches, d_model))
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.output_dim = d_model
        
    def forward(self, x):
        x = self.patch_embedding(x)
        x = x + self.pos_encoding[:, :x.size(1), :]
        
        for transformer in self.transformer_blocks:
            x = transformer(x)
        
        return x

class AdaptiveFusion(nn.Module):
    def __init__(self, lstm_dim, patch_dim, fusion_dim, fusion_type='attention'):
        super(AdaptiveFusion, self).__init__()
        
        self.fusion_type = fusion_type
        self.lstm_dim = lstm_dim
        self.patch_dim = patch_dim
        self.fusion_dim = fusion_dim
        
        if fusion_type == 'attention':
            # 注意力融合
            self.lstm_proj = nn.Linear(lstm_dim, fusion_dim)
            self.patch_proj = nn.Linear(patch_dim, fusion_dim)
            self.attention = nn.MultiheadAttention(fusion_dim, num_heads=4, batch_first=True)
            self.norm = nn.LayerNorm(fusion_dim)
            
        elif fusion_type == 'gated':
            # 门控融合
            self.lstm_proj = nn.Linear(lstm_dim, fusion_dim)
            self.patch_proj = nn.Linear(patch_dim, fusion_dim)
            self.gate = nn.Sequential(
                nn.Linear(fusion_dim * 2, fusion_dim),
                nn.Sigmoid()
            )
            
        elif fusion_type == 'concat':
            # 简单拼接
            self.fusion_proj = nn.Linear(lstm_dim + patch_dim, fusion_dim)
            
        self.output_dim = fusion_dim
        
    def forward(self, lstm_features, patch_features):
        if self.fusion_type == 'attention':
            # 投影到相同维度
            lstm_proj = self.lstm_proj(lstm_features)  # (B, T, fusion_dim)
            patch_proj = self.patch_proj(patch_features)  # (B, P, fusion_dim)
            
            # 拼接作为查询和键值
            combined = torch.cat([lstm_proj, patch_proj], dim=1)  # (B, T+P, fusion_dim)
            
            # 自注意力
            attn_out, _ = self.attention(combined, combined, combined)
            fused = self.norm(attn_out + combined)
            
            # 全局平均池化
            fused = torch.mean(fused, dim=1)  # (B, fusion_dim)
            
        elif self.fusion_type == 'gated':
            # 全局池化
            lstm_pooled = torch.mean(lstm_features, dim=1)  # (B, lstm_dim)
            patch_pooled = torch.mean(patch_features, dim=1)  # (B, patch_dim)
            
            # 投影
            lstm_proj = self.lstm_proj(lstm_pooled)
            patch_proj = self.patch_proj(patch_pooled)
            
            # 门控机制
            gate_input = torch.cat([lstm_proj, patch_proj], dim=1)
            gate_weights = self.gate(gate_input)
            
            fused = gate_weights * lstm_proj + (1 - gate_weights) * patch_proj
            
        elif self.fusion_type == 'concat':
            # 全局池化
            lstm_pooled = torch.mean(lstm_features, dim=1)
            patch_pooled = torch.mean(patch_features, dim=1)
            
            # 拼接和投影
            concatenated = torch.cat([lstm_pooled, patch_pooled], dim=1)
            fused = self.fusion_proj(concatenated)
            
        return fused

class LSTMPatchTSTHybrid(nn.Module):
    def __init__(self, input_dim, seq_len, 
                 # LSTM参数
                 lstm_hidden, lstm_layers, lstm_dropout, lstm_bidirectional,
                 # PatchTST参数
                 patch_size, patch_d_model, patch_n_heads, patch_d_ff, 
                 patch_layers, patch_dropout,
                 # 融合参数
                 fusion_dim, fusion_type):
        super(LSTMPatchTSTHybrid, self).__init__()
        
        # LSTM分支
        self.lstm_branch = LSTMBranch(
            input_dim, lstm_hidden, lstm_layers, lstm_dropout, lstm_bidirectional
        )
        
        # PatchTST分支
        self.patch_branch = PatchTSTBranch(
            input_dim, seq_len, patch_size, patch_d_model, patch_n_heads,
            patch_d_ff, patch_layers, patch_dropout
        )
        
        # 自适应融合
        self.fusion = AdaptiveFusion(
            self.lstm_branch.output_dim, 
            self.patch_branch.output_dim,
            fusion_dim, 
            fusion_type
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim // 2, 1)
        )
        
    def forward(self, x):
        # 分支特征提取
        lstm_features = self.lstm_branch(x)
        patch_features = self.patch_branch(x)
        
        # 特征融合
        fused_features = self.fusion(lstm_features, patch_features)
        
        # 分类
        output = self.classifier(fused_features)
        
        return output

# ==================== 数据预处理 ====================
def create_sequences(X, y, seq_len, w=None):
    """创建时序序列；标签与权重对齐至窗口末端"""
    sequences, labels = [], []
    weights = [] if w is not None else None
    for i in range(len(X) - seq_len + 1):
        sequences.append(X[i:i+seq_len])
        labels.append(y[i+seq_len-1])
        if w is not None:
            weights.append(w[i+seq_len-1])
    if weights is not None:
        return np.array(sequences), np.array(labels), np.array(weights, dtype=np.float32)
    return np.array(sequences), np.array(labels)

def prepare_data(X, y, seq_len, w=None):
    """准备训练数据（标准化 + 可选权重序列）"""
    if w is not None:
        X_seq, y_seq, w_seq = create_sequences(X, y, seq_len, w)
    else:
        X_seq, y_seq = create_sequences(X, y, seq_len)
        w_seq = None
    
    scaler = StandardScaler()
    B, T, F = X_seq.shape
    X_scaled = scaler.fit_transform(X_seq.reshape(-1, F)).reshape(B, T, F)
    
    return X_scaled, y_seq, scaler, w_seq

# ==================== 模型训练和评估 ====================
def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, 
                      max_epochs, patience, device):
    """训练和评估模型，增加验证损失记录，并支持AMP"""
    best_auc = 0.0
    best_val_loss = float('inf')
    patience_counter = 0
    
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    
    for epoch in range(max_epochs):
        # 训练
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                data, target, w_batch = batch
                w_batch = w_batch.to(device, non_blocking=True)
            else:
                data, target = batch
                w_batch = None
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                output = model(data)
                if w_batch is not None:
                    # 从 criterion 中提取 pos_weight（若有）
                    pos_w = getattr(criterion, 'pos_weight', None)
                    # 夹紧批次权重，避免0与极端值
                    w_batch = torch.clamp(w_batch, min=1e-6, max=1e3)
                    loss = F.binary_cross_entropy_with_logits(
                        output.squeeze(), target, weight=w_batch, pos_weight=pos_w
                    )
                else:
                    loss = criterion(output.squeeze(), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())
        
        # 验证
        model.eval()
        val_probs, val_labels = [], []
        val_weights = []
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    data, target, w_batch = batch
                    w_batch = w_batch.to(device, non_blocking=True)
                else:
                    data, target = batch
                    w_batch = None
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=amp_enabled):
                    output = model(data)
                    # 验证损失累加
                    if w_batch is not None:
                        pos_w = getattr(criterion, 'pos_weight', None)
                        w_batch = torch.clamp(w_batch, min=1e-6, max=1e3)
                        loss = F.binary_cross_entropy_with_logits(
                            output.squeeze(), target, weight=w_batch, pos_weight=pos_w
                        )
                    else:
                        loss = criterion(output.squeeze(), target)
                val_loss += float(loss.item())
                probs = torch.sigmoid(output.squeeze()).detach().cpu().numpy()
                val_probs.extend(probs)
                val_labels.extend(target.detach().cpu().numpy())
                if w_batch is not None:
                    val_weights.extend(w_batch.detach().cpu().numpy())
        
        # 稳健化AUC计算：若验证集中只有一种标签或权重异常，回退到无权重AUC或设为0.5
        try:
            unique_labels = np.unique(val_labels)
            if unique_labels.size < 2:
                val_auc = 0.5
            else:
                if len(val_weights) == len(val_labels) and len(val_weights) > 0:
                    # 将验证权重清洗为非负并归一化
                    vw = np.array(val_weights, dtype=np.float64)
                    np.nan_to_num(vw, copy=False, nan=1.0, posinf=1.0, neginf=1.0)
                    vw = np.abs(vw)
                    mean_vw = float(np.mean(vw)) if vw.size > 0 else 1.0
                    if mean_vw > 0:
                        vw = vw / mean_vw
                    val_auc = roc_auc_score(val_labels, val_probs, sample_weight=vw)
                else:
                    val_auc = roc_auc_score(val_labels, val_probs)
        except Exception:
            try:
                val_auc = roc_auc_score(val_labels, val_probs)
            except Exception:
                val_auc = 0.5
        avg_val_loss = val_loss / max(len(val_loader), 1)

        # 早停检查
        if val_auc > best_auc:
            best_auc = val_auc
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
        # 确保best_val_loss至少记录首个epoch的验证损失，避免最终为inf
        if epoch == 0 and not np.isfinite(best_val_loss):
            best_val_loss = avg_val_loss

    return best_auc, float(best_val_loss)

def cross_validate_hybrid(params, X, y, w, cv_folds, max_epochs, patience):
    """混合模型交叉验证，返回平均AUC与平均验证损失"""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    aucs = []
    val_losses = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        try:
            X_train_fold, y_train_fold = X[train_idx], y[train_idx]
            X_val_fold, y_val_fold = X[val_idx], y[val_idx]
            w_train_fold = w[train_idx] if w is not None else None
            w_val_fold = w[val_idx] if w is not None else None
            
            # 准备数据
            X_train_seq, y_train_seq, scaler, w_train_seq = prepare_data(
                X_train_fold, y_train_fold, params['seq_len'], w_train_fold
            )
            if w_val_fold is not None:
                X_val_seq, y_val_seq, w_val_seq = create_sequences(
                    X_val_fold, y_val_fold, params['seq_len'], w_val_fold
                )
            else:
                X_val_seq, y_val_seq = create_sequences(X_val_fold, y_val_fold, params['seq_len'])
                w_val_seq = None
            
            B_val, T, F = X_val_seq.shape
            X_val_scaled = scaler.transform(X_val_seq.reshape(-1, F)).reshape(B_val, T, F)
            
            # 创建训练数据集（根据是否启用采样决定是否传递权重到训练损失）
            use_sampler = getattr(args, 'use_sampler', False)
            if use_sampler:
                # 采样时避免训练环节重复加权，将训练数据集仅包含 (X, y)
                train_dataset = TensorDataset(
                    torch.tensor(X_train_seq, dtype=torch.float32),
                    torch.tensor(y_train_seq, dtype=torch.float32)
                )
            else:
                if w_train_seq is not None:
                    train_dataset = TensorDataset(
                        torch.tensor(X_train_seq, dtype=torch.float32),
                        torch.tensor(y_train_seq, dtype=torch.float32),
                        torch.tensor(w_train_seq, dtype=torch.float32)
                    )
                else:
                    train_dataset = TensorDataset(
                        torch.tensor(X_train_seq, dtype=torch.float32),
                        torch.tensor(y_train_seq, dtype=torch.float32)
                    )
            if w_val_seq is not None:
                val_dataset = TensorDataset(
                    torch.tensor(X_val_scaled, dtype=torch.float32),
                    torch.tensor(y_val_seq, dtype=torch.float32),
                    torch.tensor(w_val_seq, dtype=torch.float32)
                )
            else:
                val_dataset = TensorDataset(
                    torch.tensor(X_val_scaled, dtype=torch.float32),
                    torch.tensor(y_val_seq, dtype=torch.float32)
                )
            
            num_workers = getattr(args, 'num_workers', 0)
            pin_memory = (device.type == 'cuda' and getattr(args, 'pin_memory', False))
            persistent_workers = (num_workers > 0)

            # 构建训练加载器（可选加权采样）
            if use_sampler:
                # 采样权重：优先使用清洗后的序列权重；否则用正类加强（类比 pos_weight）
                if w_train_seq is not None and np.all(w_train_seq > 0):
                    sw = w_train_seq.astype(np.float64)
                    # 归一化均值为1，避免采样偏向过度
                    m = float(np.mean(sw)) if sw.size > 0 else 1.0
                    if m > 0:
                        sw = sw / m
                else:
                    pos_count = np.sum(y_train_seq)
                    neg_count = len(y_train_seq) - pos_count
                    auto_ratio = (neg_count / max(pos_count, 1)) if pos_count > 0 else 1.0
                    ratio = getattr(args, 'class_ratio', 0.0)
                    if not (isinstance(ratio, (int, float)) and ratio > 0):
                        ratio = auto_ratio
                    sw = np.where(y_train_seq == 1, ratio, 1.0).astype(np.float64)
                sampler = WeightedRandomSampler(torch.tensor(sw, dtype=torch.double), num_samples=len(sw), replacement=True)
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=params['batch_size'],
                    sampler=sampler,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                    persistent_workers=persistent_workers
                )
            else:
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=params['batch_size'],
                    shuffle=True,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                    persistent_workers=persistent_workers
                )
            val_loader = DataLoader(
                val_dataset,
                batch_size=params['batch_size'],
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers
            )
            
            # 创建模型
            input_dim = X_train_seq.shape[2]
            model = LSTMPatchTSTHybrid(
                input_dim=input_dim,
                seq_len=params['seq_len'],
                # LSTM参数
                lstm_hidden=params['lstm_hidden'],
                lstm_layers=params['lstm_layers'],
                lstm_dropout=params['lstm_dropout'],
                lstm_bidirectional=params['lstm_bidirectional'],
                # PatchTST参数
                patch_size=params['patch_size'],
                patch_d_model=params['patch_d_model'],
                patch_n_heads=params['patch_n_heads'],
                patch_d_ff=params['patch_d_ff'],
                patch_layers=params['patch_layers'],
                patch_dropout=params['patch_dropout'],
                # 融合参数
                fusion_dim=params['fusion_dim'],
                fusion_type=params['fusion_type']
            ).to(device)
            
            # 损失函数和优化器
            pos_count = np.sum(y_train_seq)
            neg_count = len(y_train_seq) - pos_count
            pos_weight = torch.tensor(neg_count / max(pos_count, 1), dtype=torch.float32).to(device)
            
            # 损失与优化器：启用采样时取消 pos_weight，避免双重补偿
            criterion = nn.BCEWithLogitsLoss(pos_weight=None if use_sampler else pos_weight)
            optimizer = torch.optim.AdamW(
                model.parameters(), 
                lr=params['learning_rate'], 
                weight_decay=params['weight_decay']
            )
            
            # 训练和评估
            fold_auc, fold_val_loss = train_and_evaluate(
                model, train_loader, val_loader, criterion, optimizer,
                max_epochs, patience, device
            )
            aucs.append(fold_auc)
            val_losses.append(fold_val_loss)
            
        except Exception as e:
            print(f"Fold {fold} failed: {e}")
            aucs.append(0.0)
            val_losses.append(float('inf'))
    
    return float(np.mean(aucs)), float(np.mean(val_losses))

# ==================== 分阶段优化函数 ====================
def stage1_lstm_optimization(X, y, w, n_trials):
    """第一阶段：LSTM分支参数优化（Bayes Only）"""
    print("=== 第一阶段：LSTM分支参数优化（仅贝叶斯） ===")
    imp1b = {}

    def lstm_objective(trial):
        params = {
            'seq_len': 30,
            'batch_size': 64,
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'lstm_hidden': trial.suggest_categorical('lstm_hidden', [32, 64, 128, 256]),
            'lstm_layers': trial.suggest_int('lstm_layers', 1, 3),
            'lstm_dropout': trial.suggest_float('lstm_dropout', 0.1, 0.5),
            'lstm_bidirectional': trial.suggest_categorical('lstm_bidirectional', [True, False]),
            # 固定的Patch与融合参数
            'patch_size': 5,
            'patch_d_model': 64,
            'patch_n_heads': 4,
            'patch_d_ff': 128,
            'patch_layers': 2,
            'patch_dropout': 0.2,
            'fusion_dim': 128,
            'fusion_type': 'attention'
        }
        try:
            auc, val_loss = cross_validate_hybrid(params, X, y, w, args.cv_folds, args.max_epochs, args.patience)
            trial.set_user_attr('val_loss', float(val_loss))
            return auc
        except Exception as e:
            print(f"LSTM trial failed: {e}")
            return 0.0

    stage_trials = max(1, n_trials // 3)
    print_stage_search_spaces("阶段1 贝叶斯优化", get_stage1_ranges())

    study1 = optuna.create_study(
        direction='maximize',
        study_name=f"{args.study_name}_stage1_bayes",
        sampler=TPESampler(seed=args.seed),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=20),
        storage=storage_url,
        load_if_exists=True
    )
    study1.optimize(lstm_objective, n_trials=stage_trials, timeout=args.timeout, show_progress_bar=True)
    print(f"阶段1贝叶斯优化完成：Best AUC={study1.best_value:.4f}")
    try:
        os.makedirs('gpu_comb', exist_ok=True)
        df1b = study1.trials_dataframe()
        df1b.to_csv('gpu_comb/comb_stage1_trials.csv', index=False)
        with open('gpu_comb/comb_stage1_bayes_best_params.json', 'w') as f:
            json.dump({**study1.best_params, 'best_auc': study1.best_value, 'stage': 'bayes'}, f, indent=2)
        imp1b = get_param_importances(study1)
        pd.DataFrame([{'parameter': k, 'importance': v} for k, v in imp1b.items()]) \
          .sort_values('importance', ascending=False).to_csv('gpu_comb/comb_stage1_param_importance.csv', index=False)
    except Exception as e:
        print(f"阶段1贝叶斯保存/重要性失败: {e}")

    return study1.best_params, float(study1.best_value), imp1b

def stage2_patch_optimization(X, y, w, n_trials, best_lstm_params):
    """第二阶段：PatchTST分支参数优化（烟测锁定patch_size + 纯贝叶斯）"""
    print("=== 第二阶段：PatchTST分支参数优化（先patch_size，再其他参数） ===")
    imp2b = {}
    os.makedirs('gpu_comb', exist_ok=True)

    def build_baseline_params(patch_size_value):
        params = {
            'seq_len': 30,
            'batch_size': 64,
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'lstm_hidden': best_lstm_params['lstm_hidden'],
            'lstm_layers': best_lstm_params['lstm_layers'],
            'lstm_dropout': best_lstm_params['lstm_dropout'],
            'lstm_bidirectional': best_lstm_params['lstm_bidirectional'],
            'patch_size': patch_size_value,
            'patch_d_model': 128,
            'patch_n_heads': 4,
            'patch_d_ff': 256,
            'patch_layers': 2,
            'patch_dropout': 0.2,
            'fusion_dim': 128,
            'fusion_type': 'attention'
        }
        return params

    # 1) 冒烟测试（若未指定 --patch_size）
    best_patch_size = getattr(args, 'patch_size', None)
    smoke_records = []
    if best_patch_size is None:
        try:
            candidates = [int(x) for x in getattr(args, 'smoke_patch_sizes', '2,4,8,16').split(',') if x.strip()]
        except Exception:
            candidates = [2, 4, 8, 16]
        print(f"Patch Size 冒烟候选: {candidates}")
        smoke_cv = max(1, int(getattr(args, 'smoke_cv_folds', 2)))
        smoke_epochs = max(1, int(getattr(args, 'smoke_epochs', 10)))
        smoke_patience = max(1, min(smoke_epochs // 2, getattr(args, 'patience', 5)))
        for psize in candidates:
            params = build_baseline_params(psize)
            try:
                auc, val_loss = cross_validate_hybrid(params, X, y, w, smoke_cv, smoke_epochs, smoke_patience)
            except Exception as e:
                print(f"Smoke test failed for patch_size={psize}: {e}")
                auc, val_loss = 0.0, float('inf')
            print(f"Smoke: patch_size={psize} | AUC={auc:.4f} | ValLoss={val_loss:.4f}")
            smoke_records.append({'patch_size': psize, 'auc': float(auc), 'val_loss': float(val_loss)})

        try:
            df_smoke = pd.DataFrame(smoke_records)
            df_smoke.to_csv('gpu_comb/comb_stage2_patchsize_smoke.csv', index=False)
        except Exception as e:
            print(f"冒烟结果保存失败: {e}")

        # 选择烟测最佳
        if smoke_records:
            best_patch_size = max(smoke_records, key=lambda r: r['auc'])['patch_size']
            print(f"烟测最佳patch_size={best_patch_size}")
        else:
            best_patch_size = 4

    # 分配阶段trial数
    stage_trials = max(1, n_trials // 3)

    # 2) 贝叶斯优化（仅优化 patch_size，其它参数固定；若提供--patch_size则跳过）
    size_trials = 0
    if best_patch_size is None:
        size_trials = max(10, stage_trials // 2)
        print_stage_search_spaces("阶段2a 贝叶斯优化（patch_size）", {'patch_size': 'int [2, 16]'})
        def patch_size_objective(trial):
            psize = trial.suggest_int('patch_size', 2, 16)
            params = build_baseline_params(psize)
            try:
                auc, val_loss = cross_validate_hybrid(params, X, y, w, args.cv_folds, args.max_epochs, args.patience)
                trial.set_user_attr('val_loss', float(val_loss))
                return auc
            except Exception as e:
                print(f"Patch size trial failed: {e}")
                return 0.0

        study_ps = optuna.create_study(
            direction='maximize',
            study_name=f"{args.study_name}_stage2_patchsize_bayes",
            sampler=TPESampler(seed=args.seed),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10),
            storage=storage_url,
            load_if_exists=True
        )
        study_ps.optimize(patch_size_objective, n_trials=size_trials, timeout=args.timeout, show_progress_bar=True)
        print(f"阶段2a 贝叶斯（patch_size）完成：Best AUC={study_ps.best_value:.4f}")
        try:
            df_ps = study_ps.trials_dataframe()
            # 统一汇总到 comb_stage2_trials.csv
            if os.path.exists('gpu_comb/comb_stage2_trials.csv'):
                try:
                    prev = pd.read_csv('gpu_comb/comb_stage2_trials.csv')
                    pd.concat([prev, df_ps], ignore_index=True).to_csv('gpu_comb/comb_stage2_trials.csv', index=False)
                except Exception:
                    df_ps.to_csv('gpu_comb/comb_stage2_trials.csv', index=False)
            else:
                df_ps.to_csv('gpu_comb/comb_stage2_trials.csv', index=False)
            with open('gpu_comb/comb_stage2_patchsize_bayes_best.json', 'w') as f:
                json.dump({**study_ps.best_params, 'best_auc': study_ps.best_value, 'stage': 'bayes_patchsize'}, f, indent=2)
        except Exception as e:
            print(f"阶段2a 结果保存失败: {e}")

        # 更新最佳patch_size
        try:
            best_patch_size = int(study_ps.best_params.get('patch_size', best_patch_size))
        except Exception:
            pass
    else:
        print(f"跳过阶段2a：使用指定 patch_size={best_patch_size}")

    print(f"确定的最佳 patch_size = {best_patch_size}")

    # 3) 贝叶斯优化（优化其它PatchTST参数，固定patch_size）
    print_stage_search_spaces("阶段2b 贝叶斯优化（其它Patch参数）", get_stage2_ranges())
    def patch_params_objective(trial):
        params = {
            'seq_len': 30,
            'batch_size': 64,
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'lstm_hidden': best_lstm_params['lstm_hidden'],
            'lstm_layers': best_lstm_params['lstm_layers'],
            'lstm_dropout': best_lstm_params['lstm_dropout'],
            'lstm_bidirectional': best_lstm_params['lstm_bidirectional'],
            # 固定最佳patch_size
            'patch_size': best_patch_size,
            # 其它Patch参数（优化目标）
            'patch_d_model': trial.suggest_categorical('patch_d_model', [32, 64, 128, 256]),
            'patch_n_heads': trial.suggest_categorical('patch_n_heads', [2, 4, 8]),
            'patch_d_ff': trial.suggest_categorical('patch_d_ff', [64, 128, 256, 512]),
            'patch_layers': trial.suggest_int('patch_layers', 1, 4),
            'patch_dropout': trial.suggest_float('patch_dropout', 0.1, 0.5),
            # 融合参数（固定）
            'fusion_dim': 128,
            'fusion_type': 'attention'
        }
        # n_heads与d_model约束
        if params['patch_d_model'] % params['patch_n_heads'] != 0:
            valid_heads = [h for h in [2, 4, 8] if params['patch_d_model'] % h == 0]
            params['patch_n_heads'] = valid_heads[0] if valid_heads else 2
        try:
            auc, val_loss = cross_validate_hybrid(params, X, y, w, args.cv_folds, args.max_epochs, args.patience)
            trial.set_user_attr('val_loss', float(val_loss))
            return auc
        except Exception as e:
            print(f"Patch params trial failed: {e}")
            return 0.0

    param_trials = max(1, stage_trials - size_trials)
    study2 = optuna.create_study(
        direction='maximize',
        study_name=f"{args.study_name}_stage2_params_bayes",
        sampler=TPESampler(seed=args.seed),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=20),
        storage=storage_url,
        load_if_exists=True
    )
    study2.optimize(patch_params_objective, n_trials=param_trials, timeout=args.timeout, show_progress_bar=True)
    print(f"阶段2b 贝叶斯（其它Patch参数）完成：Best AUC={study2.best_value:.4f}")
    try:
        df2b = study2.trials_dataframe()
        # 继续汇总到 comb_stage2_trials.csv
        if os.path.exists('gpu_comb/comb_stage2_trials.csv'):
            try:
                prev = pd.read_csv('gpu_comb/comb_stage2_trials.csv')
                pd.concat([prev, df2b], ignore_index=True).to_csv('gpu_comb/comb_stage2_trials.csv', index=False)
            except Exception:
                df2b.to_csv('gpu_comb/comb_stage2_trials.csv', index=False)
        else:
            df2b.to_csv('gpu_comb/comb_stage2_trials.csv', index=False)
        with open('gpu_comb/comb_stage2_bayes_best_params.json', 'w') as f:
            json.dump({**study2.best_params, 'patch_size': best_patch_size, 'best_auc': study2.best_value, 'stage': 'bayes_params'}, f, indent=2)
        imp2b = get_param_importances(study2)
        pd.DataFrame([{'parameter': k, 'importance': v} for k, v in imp2b.items()]) \
          .sort_values('importance', ascending=False).to_csv('gpu_comb/comb_stage2_param_importance.csv', index=False)
    except Exception as e:
        print(f"阶段2b 贝叶斯保存/重要性失败: {e}")

    best_params = {'patch_size': best_patch_size, **study2.best_params}
    return best_params, float(study2.best_value), imp2b

def stage3_fusion_optimization(X, y, w, n_trials, best_lstm_params, best_patch_params):
    """第三阶段：融合层和端到端优化（仅贝叶斯）"""
    print("=== 第三阶段：融合层和端到端优化（纯贝叶斯） ===")
    imp3b = {}

    def fusion_objective(trial):
        params = {
            # 序列和训练参数（优化）
            'seq_len': trial.suggest_int('seq_len', 20, 60, step=5),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),

            # LSTM参数（使用第一阶段最佳，允许微调）
            'lstm_hidden': best_lstm_params['lstm_hidden'],
            'lstm_layers': best_lstm_params['lstm_layers'],
            'lstm_dropout': trial.suggest_float(
                'lstm_dropout',
                max(0.1, best_lstm_params['lstm_dropout'] - 0.1),
                min(0.5, best_lstm_params['lstm_dropout'] + 0.1)
            ),
            'lstm_bidirectional': best_lstm_params['lstm_bidirectional'],

            # PatchTST参数（使用第二阶段最佳，允许微调）
            'patch_size': best_patch_params['patch_size'],
            'patch_d_model': best_patch_params['patch_d_model'],
            'patch_n_heads': best_patch_params['patch_n_heads'],
            'patch_d_ff': best_patch_params['patch_d_ff'],
            'patch_layers': best_patch_params['patch_layers'],
            'patch_dropout': trial.suggest_float(
                'patch_dropout',
                max(0.1, best_patch_params.get('patch_dropout', 0.2) - 0.1),
                min(0.5, best_patch_params.get('patch_dropout', 0.2) + 0.1)
            ),

            # 融合参数（优化目标）
            'fusion_dim': trial.suggest_categorical('fusion_dim', [64, 128, 256, 512]),
            'fusion_type': trial.suggest_categorical('fusion_type', ['attention', 'gated', 'concat'])
        }

        try:
            auc, val_loss = cross_validate_hybrid(params, X, y, w, args.cv_folds, args.max_epochs, args.patience)
            trial.set_user_attr('val_loss', float(val_loss))
            return auc
        except Exception as e:
            print(f"Fusion trial failed: {e}")
            return 0.0

    stage_trials = max(1, n_trials // 3)

    # 打印范围：动态依赖前两阶段最佳
    print_stage_search_spaces("阶段3 贝叶斯优化（融合/端到端）", get_stage3_ranges(best_lstm_params, best_patch_params))

    study3 = optuna.create_study(
        direction='maximize',
        study_name=f"{args.study_name}_stage3_bayes",
        sampler=TPESampler(seed=args.seed),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=20),
        storage=storage_url,
        load_if_exists=True
    )
    study3.optimize(fusion_objective, n_trials=stage_trials, timeout=args.timeout, show_progress_bar=True)
    print(f"阶段3贝叶斯优化完成：Best AUC={study3.best_value:.4f}")
    try:
        df3b = study3.trials_dataframe()
        df3b.to_csv('gpu_comb/comb_stage3_trials.csv', index=False)
        with open('gpu_comb/comb_stage3_bayes_best_params.json', 'w') as f:
            json.dump({**study3.best_params, 'best_auc': study3.best_value, 'stage': 'bayes'}, f, indent=2)
        imp3b = get_param_importances(study3)
        pd.DataFrame([{'parameter': k, 'importance': v} for k, v in imp3b.items()]) \
          .sort_values('importance', ascending=False).to_csv('gpu_comb/comb_stage3_param_importance.csv', index=False)
    except Exception as e:
        print(f"阶段3贝叶斯保存/重要性失败: {e}")

    return study3.best_params, float(study3.best_value), imp3b

# ==================== 主程序 ====================
if __name__ == "__main__":
    print("=== LSTM-PatchTST混合模型分阶段超参数优化 ===")
    print("Loading data...")
    X, y, w = load_dataset(args.data)
    print(f"Data shape: {X.shape}, Labels: {np.bincount(y)} | Weights: {'yes' if w is not None else 'no'}")
    
    os.makedirs('outputs', exist_ok=True)
    start_time = time.time()
    
    # 分阶段优化
    stage1_params, stage1_auc, imp1b = stage1_lstm_optimization(X, y, w, args.n_trials)
    print_stage_summary("阶段1 LSTM", get_stage1_ranges(), stage1_params, stage1_auc, imp1b)
    print(f"第一阶段最佳LSTM参数: {stage1_params}")
    
    stage2_params, stage2_auc, imp2b = stage2_patch_optimization(X, y, w, args.n_trials, stage1_params)
    print_stage_summary("阶段2 PatchTST", get_stage2_ranges(), stage2_params, stage2_auc, imp2b)
    print(f"第二阶段最佳PatchTST参数: {stage2_params}")
    
    stage3_params, stage3_auc, imp3b = stage3_fusion_optimization(X, y, w, args.n_trials, stage1_params, stage2_params)
    print_stage_summary("阶段3 融合", get_stage3_ranges(stage1_params, stage2_params), stage3_params, stage3_auc, imp3b)
    print(f"第三阶段最佳融合参数: {stage3_params}")
    
    optimization_time = time.time() - start_time
    
    # 合并最终最佳参数
    final_best_params = {}
    final_best_params.update(stage1_params)
    final_best_params.update(stage2_params)
    final_best_params.update(stage3_params)
    
    # 最终验证
    print("\n=== 最终验证 ===")
    final_auc, final_val_loss = cross_validate_hybrid(final_best_params, X, y, w, 5, args.max_epochs, args.patience)
    
    # 输出结果
    print(f"\n=== LSTM-PatchTST混合模型分阶段优化结果 ===")
    print(f"总优化时间: {optimization_time:.2f} 秒")
    print(f"最终验证AUC: {final_auc:.4f}")
    print(f"最终验证Loss: {final_val_loss:.4f}")
    
    print(f"\n最终最佳参数:")
    for key, value in final_best_params.items():
        print(f"  {key}: {value}")
    
    # 保存结果
    final_best_params['final_auc'] = float(final_auc)
    final_best_params['final_val_loss'] = float(final_val_loss)
    final_best_params['optimization_time'] = optimization_time
    final_best_params['model_type'] = 'LSTM-PatchTST-Hybrid'
    final_best_params['optimization_strategy'] = 'staged_bayesian'
    final_best_params['stage1_params'] = stage1_params
    final_best_params['stage2_params'] = stage2_params
    final_best_params['stage3_params'] = stage3_params
    
    with open('gpu_comb/comb_best_params.json', 'w') as f:
        json.dump(final_best_params, f, indent=2)
    
    # 保存分阶段结果
    stage_results = {
        'stage1_lstm': stage1_params,
        'stage2_patch': stage2_params,
        'stage3_fusion': stage3_params,
        'final_combined': final_best_params,
        'final_auc': float(final_auc),
        'final_val_loss': float(final_val_loss),
        'optimization_time': optimization_time
    }
    
    with open('gpu_comb/comb_staged_results.json', 'w') as f:
        json.dump(stage_results, f, indent=2)
    
    # 生成优化可视化
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 分阶段AUC对比（使用真实阶段 AUC）
        stages = ['阶段1\n(LSTM)', '阶段2\n(PatchTST)', '阶段3\n(融合)', '最终\n(组合)']
        stage_aucs = [stage1_auc, stage2_auc, stage3_auc, final_auc]
        
        axes[0, 0].bar(stages, stage_aucs, alpha=0.7, color=['skyblue', 'lightgreen', 'orange', 'red'])
        axes[0, 0].set_title('分阶段优化AUC进展')
        axes[0, 0].set_ylabel('AUC')
        axes[0, 0].set_ylim(0.8, 1.0)
        
        # 参数分布 - LSTM
        lstm_params = ['lstm_hidden', 'lstm_layers', 'lstm_dropout']
        lstm_values = [final_best_params.get(p, 0) for p in lstm_params]
        axes[0, 1].bar(lstm_params, lstm_values, alpha=0.7, color='skyblue')
        axes[0, 1].set_title('LSTM分支最佳参数')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 参数分布 - PatchTST
        patch_params = ['patch_size', 'patch_d_model', 'patch_n_heads', 'patch_layers']
        patch_values = [final_best_params.get(p, 0) for p in patch_params]
        axes[1, 0].bar(patch_params, patch_values, alpha=0.7, color='lightgreen')
        axes[1, 0].set_title('PatchTST分支最佳参数')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 融合策略
        fusion_info = f"融合类型: {final_best_params.get('fusion_type', 'N/A')}\n"
        fusion_info += f"融合维度: {final_best_params.get('fusion_dim', 'N/A')}\n"
        fusion_info += f"序列长度: {final_best_params.get('seq_len', 'N/A')}\n"
        fusion_info += f"学习率: {final_best_params.get('learning_rate', 'N/A'):.2e}"
        
        axes[1, 1].text(0.1, 0.5, fusion_info, fontsize=12, verticalalignment='center')
        axes[1, 1].set_title('融合层配置')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('gpu_comb/comb_staged_optimization_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    except Exception as e:
        print(f"可视化生成失败: {e}")
    
    # 生成关键参数调优曲线
    try:
        import pandas as pd
        import numpy as np
        import matplotlib.pyplot as plt
        import os
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 读取阶段 trials
        df1 = pd.read_csv('gpu_comb/comb_stage1_trials.csv') if os.path.exists('gpu_comb/comb_stage1_trials.csv') else None
        df2 = pd.read_csv('gpu_comb/comb_stage2_trials.csv') if os.path.exists('gpu_comb/comb_stage2_trials.csv') else None
        df3 = pd.read_csv('gpu_comb/comb_stage3_trials.csv') if os.path.exists('gpu_comb/comb_stage3_trials.csv') else None
        
        def plot_param_curve(ax, df, param_col, y_col='value', title=None, logx=False):
            if df is None or param_col not in df.columns:
                ax.axis('off')
                ax.set_title(f'{param_col} 无数据')
                return
            x = df[param_col]
            y = df[y_col]
            ax.scatter(x, y, alpha=0.6, s=20)
            if logx:
                ax.set_xscale('log')
            ax.set_xlabel(param_col)
            ax.set_ylabel('AUC' if y_col == 'value' else 'Val Loss')
            if title:
                ax.set_title(title)
        
        # Stage1: LSTM分支参数与AUC
        if df1 is not None:
            plot_param_curve(axes[0,0], df1, 'params_lstm_hidden', 'value', 'LSTM隐藏维度 vs AUC')
            plot_param_curve(axes[0,1], df1, 'params_lstm_layers', 'value', 'LSTM层数 vs AUC')
            plot_param_curve(axes[0,2], df1, 'params_lstm_dropout', 'value', 'LSTM Dropout vs AUC')
        else:
            axes[0,0].axis('off'); axes[0,1].axis('off'); axes[0,2].axis('off')
        
        # Stage2: PatchTST分支参数与AUC
        if df2 is not None:
            plot_param_curve(axes[1,0], df2, 'params_patch_size', 'value', 'Patch Size vs AUC')
            plot_param_curve(axes[1,1], df2, 'params_patch_d_model', 'value', 'd_model vs AUC')
            plot_param_curve(axes[1,2], df2, 'params_patch_dropout', 'value', 'Patch Dropout vs AUC')
        else:
            axes[1,0].axis('off'); axes[1,1].axis('off'); axes[1,2].axis('off')
        
        plt.tight_layout()
        plt.savefig('gpu_comb/comb_param_tuning_curves.png', dpi=300)
        plt.close()
        
        # Stage3: 学习率 vs AUC/ValLoss
        if df3 is not None and 'params_learning_rate' in df3.columns:
            fig2, ax2 = plt.subplots(figsize=(8,6))
            ax2.scatter(df3['params_learning_rate'], df3['value'], alpha=0.6, s=24, label='AUC')
            if 'user_attrs_val_loss' in df3.columns:
                ax2.scatter(df3['params_learning_rate'], df3['user_attrs_val_loss'], alpha=0.6, s=24, label='Val Loss')
            ax2.set_xscale('log')
            ax2.set_xlabel('learning_rate')
            ax2.set_ylabel('AUC / Val Loss')
            ax2.set_title('学习率与AUC/验证损失关系（Stage3）')
            ax2.legend()
            plt.tight_layout()
            plt.savefig('gpu_comb/comb_lr_tuning_curve.png', dpi=300)
            plt.close()
    except Exception as e:
        print(f"关键参数调优曲线生成失败: {e}")
    
    print(f"\n结果已保存到:")
    print(f"  - 最佳参数: gpu_comb/comb_best_params.json")
    print(f"  - 分阶段结果: gpu_comb/comb_staged_results.json")
    print(f"  - 可视化分析: gpu_comb/comb_staged_optimization_analysis.png")
    
    # 推荐的训练命令
    print(f"\n=== 推荐的训练命令 ===")
    cmd_parts = ["python 11_comb_train.py", "--model_type hybrid"]
    
    # 添加关键参数
    key_params = {
        'lstm_hidden': 'lstm_hidden_size',
        'lstm_layers': 'lstm_num_layers',
        'lstm_dropout': 'lstm_dropout',
        'patch_size': 'patch_size',
        'patch_d_model': 'patch_d_model',
        'patch_n_heads': 'patch_n_heads',
        'fusion_dim': 'attention_dim',
        'learning_rate': 'learning_rate',
        'batch_size': 'batch_size'
    }
    
    for param, cmd_arg in key_params.items():
        if param in final_best_params:
            cmd_parts.append(f"--{cmd_arg} {final_best_params[param]}")
    
    print(" ".join(cmd_parts))
    
    print(f"\n=== LSTM-PatchTST混合模型分阶段优化完成 ===")
    print(f"最佳配置已找到，最终AUC: {final_auc:.4f}")
    print(f"三阶段优化策略成功完成！")