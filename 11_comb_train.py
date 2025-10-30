#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
python 11_comb_train.py --model_type hybrid --lstm_hidden_size 256 --lstm_num_layers 2 --lstm_dropout 0.12265349721810834 --patch_size 3 --patch_d_model 64 --patch_n_heads 4 --attention_dim 256 --learning_rate 7.476312062252303e-05 --batch_size 64

================
基于 9_standar_plc.py 生成的 scaler / PCA / Patch 配置文件，
对滑窗后的 CSV 进行同样的数据预处理，再使用 (Bi)LSTM 完成
机
器故障二分类。

特点：
    • 兼容两种特征策略：PCA / Patch（自动探测）
    • 直接复用 outputs/9_scaler.pkl 等模型，保证训练推理一致性
    • 默认使用双向 LSTM + 全连接输出；可通过参数切换隐藏维度、层数、是否双向

=== 推荐的训练命令 ===
python 11_comb_train.py --model_type hybrid --lstm_hidden_size 128 --lstm_num_layers 1 --lstm_dropout 0.14236228523358338 --patch_size 16 --patch_d_model 64 --patch_n_heads 2 --attention_dim 64 --learning_rate 0.00788671412999049 --batch_size 128    

示例：

    python 11_comb_train.py --csv outputs/3c_sliding.csv --scaler outputs/9_scaler.pkl --pca outputs/9_pca.pkl --patch_cfg outputs/9_patch_cfg.pkl      --epochs 20 --batch_size 128

"""
import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, recall_score, precision_score
import matplotlib.pyplot as plt
import time
import logging
from datetime import datetime
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type == 'cuda': torch.backends.cudnn.benchmark = True

# ---------- 日志记录和时间戳函数 ----------
def setup_logging(log_file='comb_train_log.txt'):
    """设置日志记录"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def log_command_and_args(logger, args):
    """记录执行命令和参数"""
    command = ' '.join(sys.argv)
    logger.info(f"执行命令: {command}")
    logger.info(f"参数配置: {vars(args)}")

def get_timestamp():
    """生成时间戳字符串"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------- 网络定义 ---------------------------- #
class PatchTSTEncoder(nn.Module):
    """简化的PatchTST编码器，专注于局部模式识别"""
    def __init__(self, input_dim: int, patch_size: int = 8, d_model: int = 128, n_heads: int = 8):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        
        # Patch embedding
        self.patch_embedding = nn.Linear(patch_size, d_model)
        
        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 输出投影层
        self.output_proj = nn.Linear(d_model, 128)  # 固定输出128维
        
    def forward(self, x):  # x: (B, T, F)
        B, T, F = x.shape
        
        # 创建patches - 在特征维度上分patch
        if F < self.patch_size:
            # 如果特征数少于patch_size，进行padding
            x = torch.nn.functional.pad(x, (0, self.patch_size - F))
            F = self.patch_size
            
        n_patches = F // self.patch_size
        if F % self.patch_size != 0:
            # 如果不能整除，截断最后部分
            x = x[:, :, :n_patches * self.patch_size]
            
        # Reshape to patches: (B, T, n_patches, patch_size)
        x_patches = x.reshape(B, T, n_patches, self.patch_size)
        
        # 合并时间和patch维度: (B, T*n_patches, patch_size)
        x_patches = x_patches.reshape(B, T * n_patches, self.patch_size)
        
        # Patch embedding
        x_embedded = self.patch_embedding(x_patches)  # (B, T*n_patches, d_model)
        
        # Transformer encoding
        x_encoded = self.transformer(x_embedded)  # (B, T*n_patches, d_model)
        
        # Global average pooling
        x_pooled = x_encoded.mean(dim=1)  # (B, d_model)
        
        # Output projection
        output = self.output_proj(x_pooled)  # (B, 128)
        
        return output


class AttentionFusion(nn.Module):
    """注意力机制动态权重分配模块"""
    def __init__(self, lstm_dim: int = 64, patch_dim: int = 128, hidden_dim: int = 64,
                 dropout: float = 0.1, base_lstm_weight: float = 0.4, base_patch_weight: float = 0.6):
        super().__init__()
        # 维度匹配层
        self.lstm_proj = nn.Linear(lstm_dim, hidden_dim)
        self.patch_proj = nn.Linear(patch_dim, hidden_dim)
        # 注意力权重计算网络
        self.attention_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),  # 输出2个权重：[w_lstm, w_patch]
            nn.Softmax(dim=1)
        )
        # 残差与归一化
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        # 注册基准权重（PatchTST 0.6，LSTM 0.4）作为先验，引导注意力初值
        self.register_buffer('base_weights', torch.tensor([base_lstm_weight, base_patch_weight], dtype=torch.float32))

    def forward(self, lstm_features, patch_features):
        # 维度匹配
        lstm_proj = self.lstm_proj(lstm_features)
        patch_proj = self.patch_proj(patch_features)
        # 拼接后计算注意力
        concat_features = torch.cat([lstm_proj, patch_proj], dim=1)
        att = self.attention_net(concat_features)  # (B,2), Softmax已归一化
        # 结合基准权重并重新归一化
        weights = att * self.base_weights  # 逐分支缩放
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
        w_lstm = weights[:, 0:1]
        w_patch = weights[:, 1:2]
        # 加权融合
        fused = w_lstm * lstm_proj + w_patch * patch_proj
        fused = self.layer_norm(fused + lstm_proj)
        fused = self.dropout(fused)
        return fused, weights


class HybridLSTMPatchTST(nn.Module):
    """混合LSTM-PatchTST模型：分工协作的融合架构"""
    def __init__(self, input_dim: int,
                 lstm_hidden: int = 64,
                 lstm_num_layers: int = 2,
                 lstm_dropout: float = 0.2,
                 patch_size: int = 8,
                 patch_d_model: int = 128,
                 patch_n_heads: int = 8,
                 attention_dim: int = 64,
                 fusion_dropout: float = 0.1):
        super().__init__()
        # LSTM分支
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0
        )
        lstm_out_dim = lstm_hidden * 2
        # PatchTST分支
        self.patch_tst = PatchTSTEncoder(
            input_dim=input_dim,
            patch_size=patch_size,
            d_model=patch_d_model,
            n_heads=patch_n_heads
        )
        # 注意力融合（Patch输出128维→投影到attention_dim）
        self.fusion = AttentionFusion(
            lstm_dim=lstm_out_dim,
            patch_dim=128,
            hidden_dim=attention_dim,
            dropout=fusion_dropout
        )
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(attention_dim, attention_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(attention_dim // 2, 1)
        )
        
    def forward(self, x):  # x: (B, T, F)
        # LSTM分支：捕捉时序依赖
        lstm_out, _ = self.lstm(x)
        lstm_features = lstm_out[:, -1, :]  # 取最后时间步 (B, lstm_out_dim)
        
        # PatchTST分支：捕捉局部模式
        patch_features = self.patch_tst(x)  # (B, 128)
        
        # 注意力融合
        fused_features, attention_weights = self.fusion(lstm_features, patch_features)
        
        # 最终分类
        output = self.classifier(fused_features)
        
        return output.squeeze(-1), attention_weights


# 保持向后兼容的BiLSTM类
class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, bidirectional: bool = True, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )
        lstm_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(lstm_out_dim, 1)

    def forward(self, x):  # x: (B, T, F)
        out, _ = self.lstm(x)
        # 取最后时间步
        out = out[:, -1, :]
        out = self.fc(out)
        return out.squeeze(-1)

# ---------------------------- 数据预处理 ---------------------------- #
def load_and_preprocess(csv_path: str,
                        scaler_path: str,
                        pca_path: str | None = None,
                        patch_cfg_path: str | None = None,
                        seq_len: int = 1):
    """加载 CSV 并按指定 scaler / PCA / PatchCfg 做同样预处理
    修复：当当前 CSV 的数值特征列数与 scaler 所期望的维度不一致时，
    基于 patch_cfg 中保存的 feature_cols 对齐列顺序，并对缺失列用 scaler.mean_ 填充，确保 transform 维度匹配。
    """
    df = pd.read_csv(csv_path)
    # 自动推断标签列
    label_col = 'machine_failure' if 'machine_failure' in df.columns else 'Machine failure'
    # 排除时间列、标签与权重列并构建初始特征集合
    def _is_time_col(name: str) -> bool:
        s = str(name).strip().lower().replace('_', ' ').replace('-', ' ')
        return s in ('time stamp', 'timestamp', 'time step', 'timestep')
    
    def _is_fault_type_col(name: str) -> bool:
        """检查是否为故障类型列，避免标签泄漏"""
        s = str(name).strip().upper()
        return s in ('TWF', 'HDF', 'PWF', 'OSF', 'RNF')
    weight_col = 'sample_weight' if 'sample_weight' in df.columns else ('weight' if 'weight' in df.columns else None)
    exclude_cols = {label_col}
    if weight_col:
        exclude_cols.add(weight_col)
    feature_cols = [c for c in df.columns if c not in exclude_cols and not _is_time_col(c) and not _is_fault_type_col(c)]
    # 仅保留数值型特征，排除时间戳或字符串列以保持与 scaler 训练阶段一致
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    dropped_cols = sorted(set(feature_cols) - set(numeric_cols))
    if dropped_cols:
        print(f"⚠️ 检测到非数值列已被排除: {dropped_cols}")

    y = df[label_col].values.astype(np.int64)
    # 读取权重（如存在），缺失则填充为1.0
    w = None
    if weight_col:
        w_vals = df[weight_col].values.astype(np.float32)
        if np.isnan(w_vals).any():
            w_vals = np.where(np.isnan(w_vals), 1.0, w_vals)
        w = w_vals

    # ---- 标准化（按期望维度对齐列）----
    scaler = joblib.load(scaler_path)
    expected_dim = getattr(scaler, 'n_features_in_', None)
    if expected_dim is None:
        expected_dim = len(getattr(scaler, 'mean_', [])) if hasattr(scaler, 'mean_') else None

    # 若存在 patch_cfg，优先使用其中保存的特征列顺序进行对齐
    feature_cols_expected = None
    cfg = None
    if patch_cfg_path and os.path.exists(patch_cfg_path):
        try:
            cfg = joblib.load(patch_cfg_path)
            if isinstance(cfg, dict) and 'feature_cols' in cfg:
                feature_cols_expected = list(cfg['feature_cols'])
        except Exception as e:
            print(f"⚠️ 读取 patch_cfg 失败: {e}")
            cfg = None

    if feature_cols_expected is not None and expected_dim is not None and len(feature_cols_expected) == expected_dim:
        means = np.array(getattr(scaler, 'mean_', np.zeros(expected_dim)), dtype=np.float32)
        X_aligned = np.zeros((len(df), expected_dim), dtype=np.float32)
        for i, col in enumerate(feature_cols_expected):
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                col_values = df[col].values.astype(np.float32)
                # 原始空间缺失值用训练期均值填充，确保标准化后为 0
                if np.isnan(col_values).any():
                    col_values = np.where(np.isnan(col_values), means[i], col_values)
                X_aligned[:, i] = col_values
            else:
                # 缺失列：用训练期均值填充
                X_aligned[:, i] = means[i]
    else:
        # 无法获得期望列顺序，使用当前数值列，并在维度不匹配时做安全填充/截断
        X_current = df[numeric_cols].values.astype(np.float32)
        if expected_dim is not None and X_current.shape[1] != expected_dim:
            print(f"⚠️ 标准化特征维度不匹配：scaler期望{expected_dim}，当前{X_current.shape[1]}。已自动对齐/填充。")
            if X_current.shape[1] > expected_dim:
                X_aligned = X_current[:, :expected_dim]
            else:
                means = np.array(getattr(scaler, 'mean_', np.zeros(expected_dim)), dtype=np.float32)
                X_aligned = np.zeros((X_current.shape[0], expected_dim), dtype=np.float32)
                X_aligned[:, :X_current.shape[1]] = X_current
                # 右侧缺失列用训练期均值填充
                X_aligned[:, X_current.shape[1]:] = means[X_current.shape[1]:]
        else:
            X_aligned = X_current

    X_std = scaler.transform(X_aligned)
    # --- 缺失值均值填充（保持与 scaler 统计一致）---
    if np.isnan(X_std).any():
        col_means = np.nanmean(X_std, axis=0)
        # 若整列均为 NaN，则以 0 替补（已标准化）
        col_means = np.nan_to_num(col_means, nan=0.0)
        inds = np.where(np.isnan(X_std))
        X_std[inds] = np.take(col_means, inds[1])

    # ---- PCA or Patch ----
    X_proc = X_std  # fallback
    if pca_path and os.path.exists(pca_path):
        pca = joblib.load(pca_path)
        X_proc = pca.transform(X_std)
    elif cfg is not None:
        patch_size = cfg['patch_size']
        pad_len = cfg['pad_len']
        top_idx = np.array(cfg['top_idx'])
        # pad（在标准化特征维度上补零）
        if pad_len > 0:
            X_pad = np.pad(X_std, ((0, 0), (0, pad_len)), mode='constant')
        else:
            X_pad = X_std
        n_patches = X_pad.shape[1] // patch_size
        X_patch = X_pad.reshape(X_pad.shape[0], n_patches, patch_size).mean(axis=2)
        X_proc = X_patch[:, top_idx]
    else:
        print('ℹ️ 未找到 PCA 或 PatchCfg，直接使用标准化特征')

    # ---------- 按样本维做滑窗重排为 (B, T, F) ---------- #
    if isinstance(seq_len, int) and seq_len > 1:
        n = X_proc.shape[0]
        if n < seq_len:
            print(f"⚠️ 数据样本数 {n} 小于 seq_len={seq_len}，已回退为单步序列。")
            X_seq = X_proc.reshape(n, 1, -1)
            y_seq = y
            w_seq = (w if w is not None else None)
        else:
            X_list = []
            y_list = []
            w_list = [] if w is not None else None
            for i in range(n - seq_len + 1):
                X_list.append(X_proc[i:i+seq_len, :])
                y_list.append(y[i+seq_len-1])
                if w_list is not None:
                    w_list.append(w[i+seq_len-1])
            X_seq = np.stack(X_list, axis=0)
            y_seq = np.array(y_list, dtype=np.int64)
            w_seq = (np.array(w_list, dtype=np.float32) if w_list is not None else None)
    else:
        X_seq = X_proc.reshape(X_proc.shape[0], 1, -1)
        y_seq = y
        w_seq = (w if w is not None else None)
    return X_seq, y_seq, w_seq

# ---------------------------- 训练 & 评估 ---------------------------- #
def train(model, loader, criterion, optimizer, is_hybrid=False, amp=False):
    model.train()
    running_loss = 0.0
    attention_weights_history = []
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    
    for batch in loader:
        # 兼容 (X,y) 与 (X,y,w)
        if len(batch) == 3:
            X_batch, y_batch, w_batch = batch
            w_batch = w_batch.to(DEVICE, non_blocking=True)
        else:
            X_batch, y_batch = batch
            w_batch = None
        X_batch, y_batch = X_batch.to(DEVICE, non_blocking=True), y_batch.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', enabled=(amp and DEVICE.type == 'cuda')):
            if is_hybrid:
                logits, attention_weights = model(X_batch)
                # 收集注意力权重用于分析
                attention_weights_history.append(attention_weights.detach().cpu().numpy())
            else:
                logits = model(X_batch)
            
            if w_batch is not None:
                loss = F.binary_cross_entropy_with_logits(logits, y_batch.float(), weight=w_batch.float())
            else:
                loss = criterion(logits, y_batch.float())
        if amp:
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        else:
            loss.backward(); optimizer.step()
        running_loss += loss.item() * len(X_batch)
    
    avg_loss = running_loss / len(loader.dataset)
    
    if is_hybrid and attention_weights_history:
        # 计算平均注意力权重
        avg_attention = np.mean(np.concatenate(attention_weights_history, axis=0), axis=0)
        print(f"    📊 平均注意力权重 - LSTM: {avg_attention[0]:.3f}, PatchTST: {avg_attention[1]:.3f}")
    
    return avg_loss


def evaluate(model, loader, is_hybrid=False, amp=False):
    model.eval()
    y_true, y_prob = [], []
    attention_weights_history = []
    
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                X_batch, y_batch, _ = batch  # 评估指标不使用权重
            else:
                X_batch, y_batch = batch
            X_batch = X_batch.to(DEVICE, non_blocking=True)
            
            with torch.amp.autocast('cuda', enabled=(amp and DEVICE.type == 'cuda')):
                if is_hybrid:
                    logits, attention_weights = model(X_batch)
                    attention_weights_history.append(attention_weights.cpu().numpy())
                else:
                    logits = model(X_batch)
            
            prob = torch.sigmoid(logits).cpu().numpy()
            y_true.extend(y_batch.numpy())
            y_prob.extend(prob)
            
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    # 若出现 NaN / Inf，由于数值不稳定或梯度爆炸，可替换为界内值避免评估报错
    if not np.isfinite(y_prob).all():
        n_nans = np.isnan(y_prob).sum()
        n_infs = np.isinf(y_prob).sum()
        print(f"⚠️ 预测概率包含非有限值，已替换 (NaN={n_nans}, Inf={n_infs})")
        y_prob = np.nan_to_num(y_prob, nan=0.0, posinf=1.0, neginf=0.0)

    y_pred = (y_prob >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn + 1e-9)
     
    metrics = {'ACC': acc, 'REC': rec, 'PREC': prec, 'F1': f1, 'AUC': auc, 'FPR': fpr, 'label': y_true, 'prob': y_prob}
    
    if is_hybrid and attention_weights_history:
        # 分析注意力权重分布
        all_attention = np.concatenate(attention_weights_history, axis=0)
        avg_attention = np.mean(all_attention, axis=0)
    
        std_attention = np.std(all_attention, axis=0)
        
        metrics['attention_mean'] = avg_attention
        metrics['attention_std'] = std_attention
        
        print(f"    🔍 验证集注意力分析:")
        print(f"       LSTM权重: {avg_attention[0]:.3f}±{std_attention[0]:.3f}")
        print(f"       PatchTST权重: {avg_attention[1]:.3f}±{std_attention[1]:.3f}")
    
    return metrics

# ---------------------------- 主函数 ---------------------------- #

def parse_args():
    ap = argparse.ArgumentParser(description='混合LSTM-PatchTST模型训练')
    ap.add_argument('--train_csv', type=str, default='outputs_with_fe/train_comb.csv')
    ap.add_argument('--val_csv', type=str, default='outputs_with_fe/val_comb.csv')
    ap.add_argument('--test_csv', type=str, default='outputs_with_fe/test_comb.csv')
    ap.add_argument('--scaler', type=str, default='outputs_with_fe/9_scaler.pkl')
    ap.add_argument('--pca', type=str, default='outputs_with_fe/9_pca.pkl')
    ap.add_argument('--patch_cfg', type=str, default='outputs_with_fe/9_patch_cfg.pkl')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=100)
    # 兼容旧参数，但新增规范化参数名
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--bidirectional', action='store_true', default=True)
    ap.add_argument('--lr', type=float, default=1e-3)
    # 新增：LSTM分支参数
    ap.add_argument('--lstm_hidden_size', type=int, default=64, help='LSTM隐藏层维度')
    ap.add_argument('--lstm_num_layers', type=int, default=2, help='LSTM层数')
    ap.add_argument('--lstm_dropout', type=float, default=0.2, help='LSTM Dropout')
    # 新增：PatchTST分支参数
    ap.add_argument('--patch_size', type=int, default=8, help='补丁大小')
    ap.add_argument('--patch_d_model', type=int, default=128, help='PatchTST模型维度')
    ap.add_argument('--patch_n_heads', type=int, default=8, help='注意力头数')
    # 新增：融合层参数
    ap.add_argument('--attention_dim', type=int, default=64, help='注意力机制维度')
    ap.add_argument('--fusion_dropout', type=float, default=0.1, help='融合层Dropout')
    # 新增：全局参数
    ap.add_argument('--learning_rate', type=float, default=1e-3, help='学习率')
    ap.add_argument('--weight_decay', type=float, default=0.0, help='权重衰减')
    ap.add_argument('--seq_len', type=int, default=1, help='序列长度')
    ap.add_argument('--model_type', type=str, choices=['bilstm', 'hybrid'], default='hybrid',
                    help='模型类型: bilstm(传统BiLSTM) 或 hybrid(混合LSTM-PatchTST)')
    ap.add_argument('--save_attention', action='store_true', help='是否保存注意力权重分析结果')
    ap.add_argument('--amp', action='store_true', help='启用混合精度（需CUDA）')
    ap.add_argument('--num_workers', type=int, default=2, help='DataLoader 子进程数')
    ap.add_argument('--pin_memory', action='store_true', help='DataLoader pin_memory')
    ap.add_argument('--persistent_workers', action='store_true', help='DataLoader persistent_workers')
    ap.add_argument('--types_csv', type=str, default='outputs/6_data_feat_sel2comb.csv', help='含 TWF/HDF/PWF/OSF/RNF 类型列的CSV')
    # 综合评分权重（默认为等权）
    ap.add_argument('--score_w1', type=float, default=0.4, help='综合评分权重：Accuracy')
    ap.add_argument('--score_w2', type=float, default=0.3, help='综合评分权重：Recall')
    ap.add_argument('--score_w3', type=float, default=0.2, help='综合评分权重：Precision')
    ap.add_argument('--score_w4', type=float, default=0.1, help='综合评分权重：(1 - FPR)')
    return ap.parse_args()


def main():
    args = parse_args()
    
    # 初始化日志记录
    logger = setup_logging('comb_train_log.txt')
    log_command_and_args(logger, args)
    
    start_msg = f"🚀 开始训练 {args.model_type.upper()} 模型..."
    print(start_msg)
    logger.info(start_msg)
    
    # 使用三划分数据集（强制）
    if not (os.path.exists(args.train_csv) and os.path.exists(args.val_csv) and os.path.exists(args.test_csv)):
        raise FileNotFoundError(f"未找到三划分数据集，请检查路径: train={args.train_csv}, val={args.val_csv}, test={args.test_csv}")
    X_train, y_train, w_train = load_and_preprocess(args.train_csv, args.scaler, args.pca, args.patch_cfg, seq_len=args.seq_len)
    X_val, y_val, w_val       = load_and_preprocess(args.val_csv,   args.scaler, args.pca, args.patch_cfg, seq_len=args.seq_len)
    X_test, y_test, w_test    = load_and_preprocess(args.test_csv,  args.scaler, args.pca, args.patch_cfg, seq_len=args.seq_len)
    print(f"📊 训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}")
    print(f"⚖️ 综合评分权重: w1={args.score_w1:.2f}, w2={args.score_w2:.2f}, w3={args.score_w3:.2f}, w4={args.score_w4:.2f}")

    train_dataset = TensorDataset(
        torch.tensor(X_train), torch.tensor(y_train),
        torch.tensor(w_train, dtype=torch.float32) if w_train is not None else torch.ones(len(y_train), dtype=torch.float32)
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers if args.num_workers > 0 else False,
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val), torch.tensor(y_val),
        torch.tensor(w_val, dtype=torch.float32) if w_val is not None else torch.ones(len(y_val), dtype=torch.float32)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers if args.num_workers > 0 else False,
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test), torch.tensor(y_test),
        torch.tensor(w_test, dtype=torch.float32) if w_test is not None else torch.ones(len(y_test), dtype=torch.float32)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers if args.num_workers > 0 else False,
    )

    # 根据模型类型创建不同的模型
    is_hybrid = (args.model_type == 'hybrid')
    
    if is_hybrid:
        print(f"🔧 创建混合LSTM-PatchTST模型 (patch_size={args.patch_size})")
        model = HybridLSTMPatchTST(
            input_dim=X_train.shape[-1],
            lstm_hidden=args.lstm_hidden_size,
            lstm_num_layers=args.lstm_num_layers,
            lstm_dropout=args.lstm_dropout,
            patch_size=args.patch_size,
            patch_d_model=args.patch_d_model,
            patch_n_heads=args.patch_n_heads,
            attention_dim=args.attention_dim,
            fusion_dropout=args.fusion_dropout
        ).to(DEVICE)
        save_path = 'outputs/best_hybrid_lstm_patch.pth'
    else:
        print(f"🔧 创建传统BiLSTM模型")
        model = BiLSTMClassifier(
            input_dim=X_train.shape[-1],
            hidden_dim=args.lstm_hidden_size,
            num_layers=args.lstm_num_layers,
            bidirectional=args.bidirectional,
            dropout=args.lstm_dropout
        ).to(DEVICE)
        save_path = 'outputs/best_patch_lstm.pth'
    
    print(f"📈 模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_auc = 0.0
    attention_history = []
    
    train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_msg = f"[Epoch {epoch}/{args.epochs}]"
        print(f"\n{epoch_msg}")
        logger.info(epoch_msg)
        
        tr_loss = train(model, train_loader, criterion, optimizer, is_hybrid, amp=args.amp)
        metrics = evaluate(model, val_loader, is_hybrid, amp=args.amp)
        
        S_val = (args.score_w1 * metrics['ACC']
                   + args.score_w2 * metrics['REC']
                   + args.score_w3 * metrics['PREC']
                   + args.score_w4 * (1 - metrics['FPR']))
        
        metrics_msg = f"  📊 Loss={tr_loss:.4f} | ACC={metrics['ACC']:.3f} REC={metrics['REC']:.3f} PREC={metrics['PREC']:.3f} F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f} FPR={metrics['FPR']:.3f} | S={S_val:.3f}"
        print(metrics_msg)
        logger.info(metrics_msg)
        
        # 保存注意力权重历史
        if is_hybrid and 'attention_mean' in metrics:
            attention_history.append({
                'epoch': epoch,
                'lstm_weight': metrics['attention_mean'][0],
                'patch_weight': metrics['attention_mean'][1],
                'lstm_std': metrics['attention_std'][0],
                'patch_std': metrics['attention_std'][1]
            })
        
        if metrics['AUC'] > best_auc:
            best_auc = metrics['AUC']
            torch.save(model.state_dict(), save_path)
            print(f"  ✅ 新最佳 AUC={best_auc:.3f}, 模型已保存 -> {save_path}")

    train_total_sec = time.time() - train_start
    m, s = divmod(int(train_total_sec), 60)
    h, m = divmod(m, 60)
    print(f"\n⏱️ 模型训练时长: {h:02d}:{m:02d}:{s:02d} ({train_total_sec:.1f} 秒)")
    print(f"\n🎉 训练完成！最佳 AUC = {best_auc:.4f}")
    
    # 保存注意力权重分析结果
    if is_hybrid and args.save_attention and attention_history:
        global pd
        df_attention = pd.DataFrame(attention_history)
        attention_path = 'outputs/attention_weights_history.csv'
        df_attention.to_csv(attention_path, index=False)
        print(f"📋 注意力权重历史已保存 -> {attention_path}")
        
        # 打印最终的注意力权重分析
        final_attention = attention_history[-1]
        print(f"\n🔍 最终注意力权重分析:")
        print(f"   LSTM分支权重: {final_attention['lstm_weight']:.3f}±{final_attention['lstm_std']:.3f}")
        print(f"   PatchTST分支权重: {final_attention['patch_weight']:.3f}±{final_attention['patch_std']:.3f}")
        
        if final_attention['lstm_weight'] > final_attention['patch_weight']:
            print(f"   💡 模型更依赖LSTM的时序依赖特征")
        else:
            print(f"   💡 模型更依赖PatchTST的局部模式特征")

    # 重新加载最佳模型并绘制 ROC 曲线（在 main 内部保存）
    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    best_metrics = evaluate(model, test_loader, is_hybrid, amp=args.amp)
    
    # 生成时间戳并保存ROC曲线
    timestamp = get_timestamp()
    fpr, tpr, _ = roc_curve(best_metrics['label'], best_metrics['prob'])
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='orange', label=f"ROC曲线 (AUC = {best_metrics['AUC']:.3f})")
    plt.plot([0,1],[0,1],'--', color='purple')
    plt.legend(loc='lower right')
    plt.title('LSTM-PatchTST 模型 ROC曲线（测试集）')
    plt.xlabel('假阳性率 (FPR)')
    plt.ylabel('真正率 (TPR)')
    os.makedirs('results', exist_ok=True)
    roc_file = f'results/roc_comb_{timestamp}.png'
    plt.savefig(roc_file, dpi=300)
    plt.close()
    
    roc_msg = f'ROC 图已保存 -> {roc_file}'
    print(roc_msg)
    logger.info(roc_msg)

    # 打印机器故障（machine_failure）总体测试集指标
    try:
        y_true_all = best_metrics['label']
        y_prob_all = best_metrics['prob']
        y_pred_all = (y_prob_all >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_all, y_pred_all, labels=[0,1]).ravel()
        acc_all = float(accuracy_score(y_true_all, y_pred_all))
        f1_all  = float(f1_score(y_true_all, y_pred_all))
        rec_all = float(recall_score(y_true_all, y_pred_all, zero_division=0))
        fpr_all = float(fp / (fp + tn + 1e-9))
        prec_all = float(precision_score(y_true_all, y_pred_all, zero_division=0))
        overall_title = '=== 机器故障（machine_failure）总体指标（测试集） ==='
        print(f'\n{overall_title}')
        logger.info(overall_title)
        
        S_all = (args.score_w1 * acc_all
                   + args.score_w2 * rec_all
                   + args.score_w3 * prec_all
                   + args.score_w4 * (1 - fpr_all))
        
        overall_metrics = f'Accuracy: {acc_all:.4f}  Precision: {prec_all:.4f}  F1: {f1_all:.4f}  Recall: {rec_all:.4f}  AUC: {best_metrics['AUC']:.4f}  FPR: {fpr_all:.4f}  S: {S_all:.4f}'
        print(overall_metrics)
        logger.info(overall_metrics)
    except Exception as e:
        error_msg = f'总体指标打印失败：{e}'
        print(error_msg)
        logger.error(error_msg)

    # === 不同故障类型预测性能指标（LSTM-PatchTST 模型） ===
    try:
        # 在测试集上进行预测，用于与类型列对齐
        full_loader = test_loader
        model.eval()
        all_probs = []
        with torch.no_grad():
            for batch in full_loader:
                # 兼容 (X,y) 与 (X,y,w) 的批次结构，取 Xb
                Xb = batch[0]
                Xb = Xb.to(DEVICE, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=(args.amp and DEVICE.type == 'cuda')):
                    if is_hybrid:
                        logits, _ = model(Xb)
                    else:
                        logits = model(Xb)
                all_probs.extend(torch.sigmoid(logits).cpu().numpy())
        all_probs = np.array(all_probs)
        y_pred = (all_probs >= 0.5).astype(int)

        # 载入类型列数据源（优先 types_csv，不存在则回退 args.csv）
        types_path = (
             args.types_csv if os.path.exists(args.types_csv)
             else args.test_csv
         )
        df_types = pd.read_csv(types_path)
        type_cols = ['TWF','HDF','PWF','OSF','RNF']
        available_types = [c for c in type_cols if c in df_types.columns]
        if not available_types:
            print('⚠️ 数据集中未找到故障类型列（TWF/HDF/PWF/OSF/RNF），跳过类型评估。')
        else:
            n = min(len(df_types), len(y_pred))
            if len(df_types) != len(y_pred):
                print(f"⚠️ 类型标签与预测数量不一致，已按最短长度对齐: df={len(df_types)}, pred={len(y_pred)} -> n={n}")
            y_pred2 = y_pred[:n]
            y_prob2 = all_probs[:n]
            results = []
            for t in available_types:
                y_true_series = pd.to_numeric(df_types[t].iloc[:n], errors='coerce')
                # 将非零值归为正类，统一为二分类标签
                y_true = (y_true_series.fillna(0).astype(float).values > 0).astype(int)
                acc = float(accuracy_score(y_true, y_pred2))
                rec = float(recall_score(y_true, y_pred2, zero_division=0))
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred2, labels=[0,1]).ravel()
                fpr_val = float(fp / (fp + tn + 1e-9))
                # 计算每类故障的AUC（使用机器故障概率作为判别分数）
                try:
                    auc_t = float(roc_auc_score(y_true, y_prob2))
                except Exception:
                    auc_t = float('nan')
                results.append({
                    'fault_type': t,
                    # 采样量定义：1为异常，0为正常
                    'sample_size': int(np.sum(y_true)),
                    'normal_size': int(n - np.sum(y_true)),
                    'total_size': int(n),
                    'accuracy': acc,
                    'recall': rec,
                    'false_alarm_rate': fpr_val,
                    'AUC': auc_t,
                    'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)
                })
            metrics_df = pd.DataFrame(results)
            metrics_path = 'results/comb_fault_type_metrics.csv'
            metrics_df.to_csv(metrics_path, index=False, encoding='utf-8-sig')
            print('\n=== 不同故障类型预测性能指标（LSTM-PatchTST） ===')
            print(metrics_df.to_string(index=False))

            # 分组柱状图
            plt.figure(figsize=(10,6))
            x = np.arange(len(metrics_df))
            w = 0.25
            plt.bar(x - w, metrics_df['accuracy'], width=w, label='准确率')
            plt.bar(x,      metrics_df['recall'],   width=w, label='召回率')
            plt.bar(x + w,  metrics_df['false_alarm_rate'], width=w, label='误报率')
            plt.xticks(x, metrics_df['fault_type'])
            plt.ylim(0, 1.0)
            plt.title('不同故障类型预测性能（LSTM-PatchTST）')
            plt.ylabel('指标值')
            plt.legend()
            fig_path = 'results/comb_fault_type_metrics.png'
            plt.tight_layout(); plt.savefig(fig_path, dpi=300, bbox_inches='tight'); plt.close()
            print(f"类型指标图已保存 -> {fig_path}")

            # 业务建议：针对 PWF/HDF 的精度提示
            def fmt_pct(v):
                return f"{v*100:.1f}%"
            pwf_row = metrics_df.loc[metrics_df['fault_type']=='PWF']
            hdf_row = metrics_df.loc[metrics_df['fault_type']=='HDF']
            if not pwf_row.empty or not hdf_row.empty:
                print('\n— 业务建议提示 —')
                if not pwf_row.empty:
                    print(f"PWF 功率故障：准确率 {fmt_pct(float(pwf_row['accuracy'].values[0]))}，召回率 {fmt_pct(float(pwf_row['recall'].values[0]))}，误报率 {fmt_pct(float(pwf_row['false_alarm_rate'].values[0]))}。")
                if not hdf_row.empty:
                    print(f"HDF 液压故障：准确率 {fmt_pct(float(hdf_row['accuracy'].values[0]))}，召回率 {fmt_pct(float(hdf_row['recall'].values[0]))}，误报率 {fmt_pct(float(hdf_row['false_alarm_rate'].values[0]))}。")
    except Exception as e:
        error_msg = f'按故障类型评估失败：{e}'
        print(error_msg)
        logger.error(error_msg)
    
    logger.info("Comb模型训练完成!")

if __name__ == '__main__':
    main()