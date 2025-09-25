#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
11_patch_lstm.py
================
基于 9_standar_plc.py 生成的 scaler / PCA / Patch 配置文件，
对滑窗后的 CSV 进行同样的数据预处理，再使用 (Bi)LSTM 完成
机器故障二分类。

特点：
    • 兼容两种特征策略：PCA / Patch（自动探测）
    • 直接复用 outputs/9_scaler.pkl 等模型，保证训练推理一致性
    • 默认使用双向 LSTM + 全连接输出；可通过参数切换隐藏维度、层数、是否双向

示例：
    python 11_patch_lstm.py \
        --csv outputs/3c_sliding.csv \
        --scaler outputs/9_scaler.pkl \
        --pca outputs/9_pca.pkl \
        --patch_cfg outputs/9_patch_cfg.pkl \
        --epochs 20 --batch_size 128
"""
import os
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------- 网络定义 ---------------------------- #
class BiLSTMClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, bidirectional: bool = True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=0.2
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
                        patch_cfg_path: str | None = None):
    """加载 CSV 并按指定 scaler / PCA / PatchCfg 做同样预处理"""
    df = pd.read_csv(csv_path)
    # 自动推断标签列
    label_col = 'machine_failure' if 'machine_failure' in df.columns else 'Machine failure'
    feature_cols = [c for c in df.columns if c != label_col]
    # 仅保留数值型特征，排除时间戳或字符串列以保持与 scaler 训练阶段一致
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    dropped_cols = sorted(set(feature_cols) - set(numeric_cols))
    if dropped_cols:
        print(f"⚠️ 检测到非数值列已被排除: {dropped_cols}")
    feature_cols = numeric_cols

    X_raw = df[feature_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)

    # ---- 标准化 ----
    scaler = joblib.load(scaler_path)
    X_std = scaler.transform(X_raw)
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
    elif patch_cfg_path and os.path.exists(patch_cfg_path):
        cfg: dict = joblib.load(patch_cfg_path)
        patch_size = cfg['patch_size']
        pad_len = cfg['pad_len']
        top_idx = np.array(cfg['top_idx'])
        # pad
        if pad_len > 0:
            X_pad = np.pad(X_std, ((0, 0), (0, pad_len)), mode='constant')
        else:
            X_pad = X_std
        n_patches = X_pad.shape[1] // patch_size
        X_patch = X_pad.reshape(X_pad.shape[0], n_patches, patch_size).mean(axis=2)
        X_proc = X_patch[:, top_idx]
    else:
        print('ℹ️ 未找到 PCA 或 PatchCfg，直接使用标准化特征')

    # ---------- reshape 为 (samples, seq_len, feat) ---------- #
    # 假设滑窗 CSV 已经展开时间步在列方向，这里将特征维度视为时间序列长度=1
    # 如果 3c_sliding.csv 的列顺序为 t0_feature1, t1_feature1... 则可调整，这里保持简单
    X_seq = X_proc.reshape(X_proc.shape[0], 1, -1)
    return X_seq, y

# ---------------------------- 训练 & 评估 ---------------------------- #
def train(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch.float())
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * len(X_batch)
    return running_loss / len(loader.dataset)


def evaluate(model, loader):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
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
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn + 1e-9)
    return {'ACC': acc, 'F1': f1, 'AUC': auc, 'FPR': fpr}

# ---------------------------- 主函数 ---------------------------- #

def parse_args():
    ap = argparse.ArgumentParser(description='Patch / PCA 特征 + (Bi)LSTM 训练')
    ap.add_argument('--csv', type=str, default='outputs/3c_sliding.csv')
    ap.add_argument('--scaler', type=str, default='outputs/9_scaler.pkl')
    ap.add_argument('--pca', type=str, default='outputs/9_pca.pkl')
    ap.add_argument('--patch_cfg', type=str, default='outputs/9_patch_cfg.pkl')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--bidirectional', action='store_true', default=True)
    ap.add_argument('--lr', type=float, default=1e-3)
    return ap.parse_args()


def main():
    args = parse_args()
    X_seq, y = load_and_preprocess(args.csv, args.scaler, args.pca, args.patch_cfg)

    X_train, X_val, y_train, y_val = train_test_split(X_seq, y, test_size=0.2, random_state=42, stratify=y)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
                            batch_size=args.batch_size, shuffle=False)

    model = BiLSTMClassifier(input_dim=X_seq.shape[-1], hidden_dim=args.hidden,
                              num_layers=args.layers, bidirectional=args.bidirectional).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_auc = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss = train(model, train_loader, criterion, optimizer)
        metrics = evaluate(model, val_loader)
        print(f"[Epoch {epoch}/{args.epochs}] loss={tr_loss:.4f} | "
              f"ACC={metrics['ACC']:.3f} F1={metrics['F1']:.3f} AUC={metrics['AUC']:.3f} FPR={metrics['FPR']:.3f}")
        if metrics['AUC'] > best_auc:
            best_auc = metrics['AUC']
            torch.save(model.state_dict(), 'outputs/best_patch_lstm.pth')
            print(f"✅ 新最佳 AUC={best_auc:.3f}, 模型已保存 -> outputs/best_patch_lstm.pth")

    print("🎉 训练完成！最佳 AUC =", best_auc)


if __name__ == '__main__':
    main()