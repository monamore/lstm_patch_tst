#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_model_compare.py
使用 PatchTST + LSTM 并行融合完成机器故障二分类。
输入：一张包含 machine_failure 标签的 CSV（默认 outputs/train.csv）。
流程：CSV → 滑动窗口 → 标准化 → PatchTST & BiLSTM 并行 → 拼接输出 → 全连接融合 → 预测。
训练完成后将模型参数保存为 outputs/combined_model2.pth。
"""

import os, argparse, warnings, json, time, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, accuracy_score, recall_score,
                             precision_score, confusion_matrix,
                             f1_score, roc_curve, classification_report)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------- PatchTST 轻量实现（输出 patch 序列特征） -----------------
class PatchTST(nn.Module):
    """
    仅负责将长序列切分为 patch 并提取局部特征，返回 patch 级别的表示序列，形状 [B, N_patch, d_model]。
    """
    def __init__(self, input_size: int, patch_len: int = 16, d_model: int = 64, n_heads: int = 4,
                 dropout: float = 0.2, n_layers: int = 2):
        super().__init__()
        self.patch_len = patch_len
        self.d_model = d_model
        self.proj = nn.Linear(input_size * patch_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                               dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

    def forward(self, x):       # x: [B, T, F]
        B, T, F = x.shape
        pad = (-T) % self.patch_len
        if pad:
            x = torch.cat([x, x[:, -pad:, :]], dim=1)  # 简单重复末尾值进行 padding
            T = x.shape[1]
        x = x.reshape(B, T // self.patch_len, F * self.patch_len)  # [B, N_patch, F*patch]
        z = self.proj(x)
        z = self.encoder(z)                     # [B, N_patch, d_model]
        return z

# ---------------- BiLSTM -----------------
class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0,
                            bidirectional=True)
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_size * 2
        self.fc = nn.Linear(self.out_dim, 1)

    def encode(self, x):          # x: [B, T, F] -> features [B, hidden*2]
        out, _ = self.lstm(x)
        feats = out[:, -1, :]     # 取最后时间步
        feats = self.norm(feats)
        feats = self.dropout(feats)
        return feats              # [B, hidden*2]

    def forward(self, x, return_feats: bool = False):
        feats = self.encode(x)
        if return_feats:
            return feats
        logits = self.fc(feats).squeeze(-1)
        return logits            # [B]

# ---------------- Combined Model (PatchTST → LSTM) -----------------
class CombinedModel(nn.Module):
    """先由 PatchTST 提取局部特征序列，再交由 BiLSTM 捕捉长期依赖"""
    def __init__(self, input_size, patch_cfg, lstm_cfg):
        super().__init__()
        self.patch = PatchTST(input_size, **patch_cfg)
        self.lstm  = BiLSTM(patch_cfg.get('d_model', 64), **lstm_cfg)
        self.fc    = nn.Linear(self.lstm.out_dim, 1)  # BiLSTM 双向输出

    def forward(self, x):
        # 使用梯度检查点以降低显存占用，同时保持可训练性
        patch_seq = torch.utils.checkpoint.checkpoint(self.patch, x)
        lstm_feats = self.lstm.encode(patch_seq)      # [B, hidden*2]
        logits = self.fc(lstm_feats).squeeze(-1)
        return logits

# ---------------- 数据处理 -----------------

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
    # 仅保留数值型特征，且排除时间列、标签列及常见权重列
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

def sliding_window(features: np.ndarray, labels: np.ndarray, seq_len: int):
    X, y = [], []
    n = len(features)
    for i in range(0, n - seq_len + 1):
        X.append(features[i:i+seq_len, :])
        y.append(labels[i+seq_len-1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def load_csv(csv_path: str, seq_len: int):
    df = pd.read_csv(csv_path)
    # 识别并排序时间列（若存在）
    time_cols = [c for c in df.columns if _is_time_col(c)]
    if time_cols:
        df = df.sort_values(time_cols[0])
    # 识别标签列并构建特征列
    label_col = _detect_label_col(df)
    feature_cols = _build_feature_cols(df, label_col)
    features = df[feature_cols].values.astype(np.float32)
    labels = df[label_col].values.astype(np.float32)
    X, y = sliding_window(features, labels, seq_len)
    return X, y

def make_loaders(csv_path, seq_len, batch):
    # 统一的加载：按时间列排序、排除时间列，仅保留数值型特征
    X, y = load_csv(csv_path, seq_len)

    # 划分 70/15/15
    n = len(X)
    if n == 0:
        raise ValueError("滑窗后样本数为 0，请检查 seq_len 与数据长度。")
    n_train = int(n * 0.7)
    n_val   = int(n * 0.85)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val,   y_val   = X[n_train:n_val], y[n_train:n_val]
    X_test,  y_test  = X[n_val:], y[n_val:]

    # 标准化（按特征维度）
    scaler = StandardScaler()
    B, T, F = X_train.shape
    X_train = scaler.fit_transform(X_train.reshape(-1, F)).reshape(B, T, F)
    X_val   = scaler.transform(X_val.reshape(-1, F)).reshape(X_val.shape[0], T, F)
    X_test  = scaler.transform(X_test.reshape(-1, F)).reshape(X_test.shape[0], T, F)

    # 保存 scaler 以便复用
    joblib_path = os.path.join('outputs', 'compare_scaler.pkl')
    os.makedirs('outputs', exist_ok=True)
    import joblib
    joblib.dump(scaler, joblib_path)

    def to_loader(x, y, shuffle=False):
        return DataLoader(TensorDataset(torch.tensor(x), torch.tensor(y)),
                          batch_size=batch, shuffle=shuffle)
    return (to_loader(X_train, y_train, True),
            to_loader(X_val, y_val),
            to_loader(X_test, y_test))

    # 划分 70/15/15
    n = len(X)
    n_train = int(n * 0.7)
    n_val   = int(n * 0.85)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val,   y_val   = X[n_train:n_val], y[n_train:n_val]
    X_test,  y_test  = X[n_val:], y[n_val:]

    # 标准化（按特征维度）
    scaler = StandardScaler()
    B, T, F = X_train.shape
    X_train = scaler.fit_transform(X_train.reshape(-1, F)).reshape(B, T, F)
    X_val   = scaler.transform(X_val.reshape(-1, F)).reshape(X_val.shape[0], T, F)
    X_test  = scaler.transform(X_test.reshape(-1, F)).reshape(X_test.shape[0], T, F)

    joblib_path = os.path.join('outputs', 'compare_scaler.pkl')
    os.makedirs('outputs', exist_ok=True)
    import joblib
    joblib.dump(scaler, joblib_path)

    def to_loader(x, y, shuffle=False):
        return DataLoader(TensorDataset(torch.tensor(x), torch.tensor(y)),
                          batch_size=batch, shuffle=shuffle)
    return (to_loader(X_train, y_train, True),
            to_loader(X_val, y_val),
            to_loader(X_test, y_test))

# ---------------- 训练 & 评估 -----------------

def evaluate(model, loader, thr: float = 0.5):
    """返回指标与 prob/label 方便后续阈值搜索"""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = torch.sigmoid(model(xb)).cpu().numpy()
            preds.append(out); labels.append(yb.numpy())
    p = np.concatenate(preds); l = np.concatenate(labels)
    auc = roc_auc_score(l, p)
    apred = (p > thr).astype(int)
    # 额外指标
    prec = precision_score(l, apred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(l, apred).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(AUC=auc,
                ACC=accuracy_score(l, apred),
                REC=recall_score(l, apred),
                PREC=prec,
                FPR=fpr_val,
                F1=f1_score(l, apred),
                prob=p, label=l)


def train(model, train_loader, val_loader, epochs, criterion, optimizer, scheduler, patience):
    best_auc, counter, best_state = 0, 0, None
    for ep in range(epochs):
        model.train(); loss_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
    
        # 验证
        val_metrics = evaluate(model, val_loader)
        val_auc = val_metrics['AUC']
        print(f"Epoch {ep+1} Loss {loss_sum/len(train_loader):.4f} Val AUC {val_auc:.3f}  LR {optimizer.param_groups[0]['lr']:.2e}")
    
        # scheduler 更新
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_auc)
            else:
                scheduler.step()
    
        # 早停
        if val_auc > best_auc:
            best_auc, counter, best_state = val_auc, 0, model.state_dict()
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered.")
                break
    
    model.load_state_dict(best_state)
    return model

# ---------------- 主入口 -----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='outputs/trainCombXgboost.csv', help='训练集 CSV (经过类别不平衡处理)')
    parser.add_argument('--val_csv', type=str, default='outputs/validationComb.csv', help='验证集 CSV')
    parser.add_argument('--test_csv', type=str, default='outputs/testComb.csv', help='测试集 CSV')
    parser.add_argument('--seq_len', type=int, default=48)
    parser.add_argument('--batch', type=int, default=32, help='批大小 (默认 32，优化值)')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数 (默认 50)')
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lr', type=float, default=5e-4)

    # PatchTST
    parser.add_argument('--patch_len', type=int, default=12)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--patch_dropout', type=float, default=0.5)
    # LSTM
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--lstm_dropout', type=float, default=0.3)
    # 优化器 & 学习率调度
    parser.add_argument('--weight_decay', type=float, default=0.1, help='AdamW 的 weight decay 系数')
    parser.add_argument('--scheduler', type=str, choices=['none', 'plateau', 'cosine'], default='plateau', help='学习率调度策略')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='学习率调度器允许的最小 lr')
    args = parser.parse_args()
    # 生成时间戳用于结果文件与图像命名
    ts = time.strftime('%Y%m%d_%H%M%S')
    res_path = os.path.join('outputs', f'res_{ts}.txt')
    roc_path = os.path.join('outputs', f'roc_{ts}.png')



    if os.path.exists(args.val_csv) and os.path.exists(args.test_csv):
        # 使用外部分割的数据集
        X_train, y_train = load_csv(args.input, args.seq_len)
        X_val, y_val     = load_csv(args.val_csv, args.seq_len)
        X_test, y_test   = load_csv(args.test_csv, args.seq_len)

        scaler = StandardScaler()
        B, T, F = X_train.shape
        X_train = scaler.fit_transform(X_train.reshape(-1, F)).reshape(B, T, F)
        X_val   = scaler.transform(X_val.reshape(-1, F)).reshape(X_val.shape[0], T, F)
        X_test  = scaler.transform(X_test.reshape(-1, F)).reshape(X_test.shape[0], T, F)

        def to_loader(x, y, shuffle=False):
            return DataLoader(TensorDataset(torch.tensor(x), torch.tensor(y)),
                              batch_size=args.batch, shuffle=shuffle)
        train_loader = to_loader(X_train, y_train, True)
        val_loader   = to_loader(X_val, y_val)
        test_loader  = to_loader(X_test, y_test)
    else:
        train_loader, val_loader, test_loader = make_loaders(args.input, args.seq_len, args.batch)
    # 类别权重
    y_train = np.concatenate([y.numpy() for _, y in train_loader])
    pos = y_train.sum(); neg = len(y_train) - pos
    pos_weight = torch.tensor(neg/pos if pos else 1.0).to(device)

    # 构建模型
    patch_cfg = dict(patch_len=args.patch_len, d_model=args.d_model,
                     n_heads=args.n_heads, dropout=args.patch_dropout)
    lstm_cfg  = dict(hidden_size=args.hidden, num_layers=args.layers, dropout=args.lstm_dropout)
    sample_x, _ = next(iter(train_loader))
    input_size = sample_x.shape[-1]
    model = CombinedModel(input_size, patch_cfg, lstm_cfg).to(device)
    # 优化器 & 调度器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, min_lr=args.min_lr)
    elif args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    t0 = time.perf_counter()
    model = train(model, train_loader, val_loader, args.epochs, criterion, optimizer, scheduler, args.patience)
    train_time = time.perf_counter() - t0

    # 在验证集搜索最佳阈值
    val_metrics = evaluate(model, val_loader, thr=0.5)
    probs, labels = val_metrics['prob'], val_metrics['label']
    best_thr, best_f1 = 0.5, val_metrics['F1']
    for thr in np.linspace(0.1, 0.9, 81):
        f1 = f1_score(labels, (probs > thr).astype(int))
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    print(f"验证集最佳阈值: {best_thr:.2f} 对应 F1={best_f1:.3f}")

    # 评估
    metrics = evaluate(model, test_loader, thr=best_thr)

    # 计算加权综合评分
    weights = dict(ACC=0.4, REC=0.3, PREC=0.2, FPR=0.1)
    composite = (metrics['ACC']*weights['ACC'] +
                 metrics['REC']*weights['REC'] +
                 metrics['PREC']*weights['PREC'] +
                 (1-metrics['FPR'])*weights['FPR'])
    metrics['COMPOSITE'] = composite

    # 推断耗时与损失
    criterion = nn.BCEWithLogitsLoss()
    t_inf = time.perf_counter()
    model.eval(); test_loss = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            test_loss += criterion(logits, yb).item()
    test_loss /= len(test_loader)
    infer_time = time.perf_counter() - t_inf

    print("\n测试集评估指标:")
    print(f"Accuracy : {metrics['ACC']:.4f}")
    print(f"F1 Score : {metrics['F1']:.4f}")
    print(f"ROC AUC  : {metrics['AUC']:.4f}")
    print("分类报告:\n", classification_report(metrics['label'], (metrics['prob']>best_thr).astype(int), zero_division=0))
    print(f"推断耗时       : {infer_time:.2f} s")
    import psutil, gc
    mem_mb = psutil.Process(os.getpid()).memory_info().rss/1024/1024
    print(f"CPU 内存峰值   : {mem_mb:.2f} MB")
    try:
        gpu_mem = torch.cuda.max_memory_allocated()/1024/1024 if torch.cuda.is_available() else None
        print(f"GPU 显存峰值  : {gpu_mem:.2f} MB" if gpu_mem else "GPU 显存峰值  : 未检测到 GPU 或获取失败")
    except Exception:
        print("GPU 显存峰值  : 未检测到 GPU 或获取失败")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {metrics['ACC']:.4f}")
    print(f"Test ROC AUC: {metrics['AUC']:.4f}")
    # False Positive Rate
    tn, fp, fn, tp = confusion_matrix(metrics['label'], (metrics['prob']>best_thr).astype(int)).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) else 0.0
    print(f"False Positive Rate (FPR): {fpr_val:.4f}")
    print(f"综合评价分数 (加权): {metrics['COMPOSITE']:.4f}\n")

    # 保存模型
    os.makedirs('outputs', exist_ok=True)
    torch.save(model.state_dict(), 'outputs/combined_model2.pth')
    print('模型已保存为 outputs/combined_model2.pth')

    # ROC 绘图
    fpr, tpr, _ = roc_curve(metrics['label'], metrics['prob'])
    plt.figure(); plt.plot(fpr, tpr, color='orange', label=f"AUC={metrics['AUC']:.3f}")
    plt.plot([0,1],[0,1], linestyle='--', color='purple'); plt.legend(); plt.title('ROC')
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f'训练耗时 {train_time:.1f} 秒')

    # 写入结果文件
    with open(res_path, 'w', encoding='utf-8') as fw:
        fw.write(f"Command: python {' '.join(sys.argv)}\n")
        fw.write(f"Timestamp: {ts}\n")
        fw.write("\n测试集评估指标:\n")
        fw.write(f"Accuracy : {metrics['ACC']:.4f}\n")
        fw.write(f"F1 Score : {metrics['F1']:.4f}\n")
        fw.write(f"ROC AUC  : {metrics['AUC']:.4f}\n")
        fw.write(f"FPR      : {fpr_val:.4f}\n")
        fw.write(f"Test Loss: {test_loss:.4f}\n")
        fw.write(f"Train Time: {train_time:.1f}s  Infer Time: {infer_time:.2f}s\n")
        fw.write("\nClassification Report:\n")
        fw.write(classification_report(metrics['label'], (metrics['prob']>best_thr).astype(int), zero_division=0))
    print(f'结果已保存至 {res_path}')

if __name__ == '__main__':
    main()
