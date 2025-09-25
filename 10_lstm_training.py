#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_lstm_complete.py
一键 LSTM 回归 / 分类训练脚本
支持 CSV → 滑动窗口 → 标准化 → 双向 LSTM → 早停 → ROC
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, roc_curve,
                             classification_report, mean_squared_error)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


##执行脚本。建议先从方案 3 起步，观察验证集 AUC 与收敛速度，再微调 --class_ratio 、 --hidden 、 --layers 等超参。
#方案一：仅使用 pos_weight （类别权重） 采样保持随机 shuffle ，显式关闭采样（需在脚本中支持 --no_sampler ，否则忽略即可）
#python 10_lstm_training.py --class_ratio 3 --seq_len 20 --hidden 128 --layers 3 --dropout 0.2 --batch 256 --epochs 100 --patience 15 --lr 0.004 --task classification --no_sampler

#方案二：仅使用 WeightedRandomSampler（批次均衡采样），将类别权重设为 1 ≈ 无效化，再利用采样自动平衡：
#python 10_lstm_training.py --class_ratio 1 --seq_len 20 --hidden 128 --layers 3 --dropout 0.2 --batch 64 --epochs 100 --patience 15 --lr 0.004 --task classification

#方案三：同时使用权重 + 采样（双保险） 适度权重（2）+ 采样，常见于极度不平衡：
#python 10_lstm_training.py --class_ratio 2 --seq_len 20 --hidden 128 --layers 3 --dropout 0.2 --batch 64 --epochs 100 --patience 15 --lr 0.004 --task classification

#python 10_lstm_training.py --seq_len 20 --hidden 128 --layers 3 --dropout 0.1 --batch 64 --epochs 100 --patience 15 --lr 0.1 --task classification

# ---------- 参数 ----------
parser = argparse.ArgumentParser(description="Complete LSTM pipeline")
# 数据路径，可单独指定，也可直接使用默认 outputs 下三分数据
parser.add_argument('--train', type=str, default='train.csv', help='训练集文件名 (outputs 目录下)')
parser.add_argument('--val',   type=str, default='validation.csv', help='验证集文件名 (outputs 目录下)')
parser.add_argument('--test',  type=str, default='test.csv', help='测试集文件名 (outputs 目录下)')
# 网络结构与训练超参
parser.add_argument('--seq_len', type=int, default=20, help='序列长度 / 窗口长度')
parser.add_argument('--hidden',  type=int, default=128, help='LSTM 隐层神经元数')
parser.add_argument('--layers',  type=int, default=2, help='LSTM 层数')
parser.add_argument('--dropout', type=float, default=0.2, help='Dropout 比例')
parser.add_argument('--batch',   type=int, default=64, help='批大小')
parser.add_argument('--epochs',  type=int, default=100, help='最大训练轮数')
parser.add_argument('--patience', type=int, default=15, help='早停耐心值')
parser.add_argument('--lr',      type=float, default=1e-1, help='学习率')
parser.add_argument('--task',    choices=['regression', 'classification'], default='classification', help='任务类型')
parser.add_argument('--class_ratio', type=float, default=None,
                    help='手动设置正负样本比例 pos_weight=neg/pos (若为空则自动计算)')
parser.add_argument('--weight_decay', type=float, default=0.0, help='L2 正则系数')
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs('outputs', exist_ok=True)

# ---------- 0. EarlyStopping ----------
class EarlyStopping:
    """提前停止以防过拟合——监控指标越小越好（如 val_loss 或 -val_auc）"""
    def __init__(self, patience=10, delta=0.0, path='outputs/best_lstm.pth'):
        self.patience = patience  # 连续多少 epoch 未提升则停止
        self.delta = delta        # 最小改善阈值
        self.path = path
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score, model):
        # score 越小越好；val_loss 直接传入，AUC 需取负值
        if self.best_score is None or score < self.best_score - self.delta:
            self.best_score = score
            self._save_checkpoint(model)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def _save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)

# ---------- 1. 数据 ----------
def load_data(path, seq_len):
    # 统一前缀：7_final_data
    base_dir = 'outputs'
    if path.endswith('.npy'):
        X = np.load(os.path.join(base_dir, path.replace('.csv', '_X.npy')))
        y = np.load(os.path.join(base_dir, path.replace('.csv', '_y.npy')))
        # 自动修正 y 的 shape
        if len(y.shape) == 3:
            y = y[:, -1]  # 只取每个窗口最后一个时间步
        if len(y.shape) == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
    else:
        # CSV 也统一在 7_final_data 下读取
        csv_path = os.path.join(base_dir, path)
        df = pd.read_csv(csv_path)
        cols = [c for c in df.columns if c != 'machine_failure']
        X_full = df[cols].values.astype(float)
        y_full = df['machine_failure'].values.astype(float)
        # 滑动窗口
        X, y = [], []
        for i in range(len(df) - seq_len):
            X.append(X_full[i:i+seq_len])
            y.append(y_full[i+seq_len])
        X, y = np.array(X), np.array(y)
    print('X shape:', X.shape, 'y shape:', y.shape)  # 调试用
    return X, y

X_train, y_train = load_data(args.train, args.seq_len)
X_val, y_val = load_data(args.val, args.seq_len)
X_test, y_test = load_data(args.test, args.seq_len)

# 强制转为 numpy 数组，防止后续 shape/reshape 报错
X_train = np.array(X_train)
y_train = np.array(y_train)
X_val = np.array(X_val)
y_val = np.array(y_val)
X_test = np.array(X_test)
y_test = np.array(y_test)

# === 输入维度 ===
if X_train.ndim == 3:
    input_size = X_train.shape[2]
else:
    input_size = X_train.shape[1]

# === 新增：计算类别权重，用于处理类别不平衡 ===
# === 更新：类别权重 ===
if args.task == 'classification':
    positive = float(y_train.sum())
    negative = float(len(y_train) - positive)
    if args.class_ratio is not None and args.class_ratio > 0:
        pos_weight_value = args.class_ratio
    else:
        pos_weight_value = negative / max(positive, 1)
    pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32).to(device)
else:
    pos_weight = None

# 数据标准化
scaler = StandardScaler()

# 检查 X_train 是否为三维，如果是，则按特征维度进行标准化
if X_train.ndim == 3:
    B, T, F = X_train.shape
    X_train_scaled = scaler.fit_transform(X_train.reshape(-1, F)).reshape(B, T, F)
    X_val_scaled = scaler.transform(X_val.reshape(-1, F)).reshape(-1, T, F)
    X_test_scaled = scaler.transform(X_test.reshape(-1, F)).reshape(-1, T, F)
else:
    # 如果不是三维，直接标准化
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, 'outputs/lstm_scaler.pkl')

# ---------- 3. DataLoader ----------
def to_loader(x, y, batch, shuffle=False):
    return DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32),
                                    torch.tensor(y, dtype=torch.float32)),
                      batch_size=batch, shuffle=shuffle)

from torch.utils.data import WeightedRandomSampler
if args.task == 'classification':
    # 为每个样本准备权重，正样本权重大，保证批次均衡
    sample_weights = np.where(y_train == 1, pos_weight_value, 1.0)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                                            torch.tensor(y_train, dtype=torch.float32)),
                              batch_size=args.batch, sampler=sampler)
else:
    train_loader = to_loader(X_train_scaled, y_train, args.batch, True)
val_loader = to_loader(X_val_scaled, y_val, args.batch, False)
test_loader  = to_loader(X_test_scaled,  y_test,  args.batch, False)

# ---------- 4. 模型 ----------
class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, task):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0,
                            bidirectional=True)
        self.dropout_layer = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size * 2)  # 新增：LayerNorm
        self.fc = nn.Linear(hidden_size * 2, 1)
        self.task = task  # 'regression' or 'classification'

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.norm(out)                  # 新增：归一化
        out = self.dropout_layer(out)         # Dropout 保持不变
        out = self.fc(out)
        return out.squeeze()

model = BiLSTM(F, args.hidden, args.layers, args.dropout, args.task).to(device)

# ---------- 5. 损失/优化 ----------
if args.task == 'classification':
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
else:
    criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

# ---------- 6. 早停 & 调度 ----------
early_stopping = EarlyStopping(args.patience)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=5)

# === 修复：初始化 AUC 记录，避免 NameError ===
best_auc = 0.0

# ---------- 7. 训练 ----------
for epoch in range(args.epochs):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += criterion(model(xb), yb).item()
    val_loss /= len(val_loader)
    print(f"Epoch {epoch+1:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")
    early_stopping(val_loss, model)
    # —— 验证阶段计算 AUC ——
    if args.task == 'classification':
        # 计算 AUC
        all_probs, all_labels = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                all_probs.extend(torch.sigmoid(model(xb)).cpu().numpy())
                all_labels.extend(yb.numpy())
        val_auc = roc_auc_score(all_labels, all_probs)
        print(f"Epoch {epoch+1:03d} | Train {train_loss:.4f} | ValLoss {val_loss:.4f} | ValAUC {val_auc:.4f}")
        # 以 AUC 触发早停/调度
        early_stopping(-val_auc, model)   # EarlyStopping 内部取反后即使用正向 AUC
        scheduler.step(val_auc)
        if val_auc > best_auc:
            best_auc = val_auc
    else:
        print(f"Epoch {epoch+1:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")
        early_stopping(val_loss, model)
        scheduler.step(-val_loss)  # 若需要回归任务，调度器需改 mode='min'

    if early_stopping.early_stop:
        print("Early stopping triggered.")
        break
        
    # 每轮结束后调用: 
    # scheduler.step(val_auc)  # 已在上方按任务类型调用，避免重复

# ---------- 8. 评估 ----------
model.load_state_dict(torch.load('outputs/best_lstm.pth'))
model.eval()
with torch.no_grad():
    preds = torch.sigmoid(model(torch.tensor(X_test_scaled, dtype=torch.float32).to(device))).cpu().numpy()

if args.task == 'classification':
    pred_cls = (preds > 0.5).astype(int)
    print(classification_report(y_test, pred_cls, zero_division=0))
    auc = roc_auc_score(y_test, preds)
    fpr, tpr, _ = roc_curve(y_test, preds)
    plt.plot(fpr, tpr, label=f'AUC={auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.legend(); plt.title("ROC")
    plt.savefig('outputs/roc_curve.png', dpi=300)
    # 可选：用 PIL 重新保存去掉 ICC
    Image.open('outputs/roc_curve.png').save('outputs/roc_curve_clean.png', icc_profile=None)
    
else:
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    print("RMSE:", rmse)