#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_lstm_complete.py
一键 LSTM 回归 / 分类训练脚本
支持 CSV → 滑动窗口 → 标准化 → 双向 LSTM → 早停 → ROC
"""
"""
python 10_lstm_train.py --seq_len 30 --keep_ratio 0.5177356714559279 --lr 0.00023128785378735489 --hidden 128 --layers 1 --dropout 0.31023753595167713 --batch 128 --weight_decay 7.925764853332031e-06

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
                             classification_report, mean_squared_error,
                             accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
from PIL import Image
import sys
import datetime
import logging

# 日志记录功能
def setup_logging(output_dir, script_name="lstm_train"):
    """设置日志记录"""
    log_filename = f"{script_name}_log.txt"
    log_path = os.path.join(output_dir, log_filename)
    
    # 创建logger
    logger = logging.getLogger('training_logger')
    logger.setLevel(logging.INFO)
    
    # 清除已有的handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # 创建文件handler
    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # 创建控制台handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    # 创建formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def log_command_and_args(logger, args):
    """记录执行命令和参数"""
    logger.info("="*80)
    logger.info("开始新的训练会话")
    logger.info("="*80)
    
    # 记录执行命令
    command_line = " ".join(sys.argv)
    logger.info(f"执行命令: {command_line}")
    
    # 记录所有参数
    logger.info("训练参数:")
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")
    logger.info("-"*80)

def get_timestamp():
    """获取当前时间戳字符串"""
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

##执行脚本。建议先从方案 3 起步，观察验证集 AUC 与收敛速度，再微调 --class_ratio 、 --hidden 、 --layers 等超参。
#方案一：仅使用 pos_weight （类别权重） 采样保持随机 shuffle ，显式关闭采样（需在脚本中支持 --no_sampler ，否则忽略即可）
#python 10_lstm_train.py --class_ratio 3 --seq_len 20 --hidden 128 --layers 3 --dropout 0.2 --batch 256 --epochs 100 --patience 15 --lr 0.004 --task classification --no_sampler

#方案二：仅使用 WeightedRandomSampler（批次均衡采样），将类别权重设为 1 ≈ 无效化，再利用采样自动平衡：
#python 10_lstm_train.py --class_ratio 1 --seq_len 20 --hidden 128 --layers 3 --dropout 0.2 --batch 64 --epochs 100 --patience 15 --lr 0.004 --task classification

#方案三：同时使用权重 + 采样（双保险） 适度权重（2）+ 采样，常见于极度不平衡：
#python 10_lstm_train.py --class_ratio 2 --seq_len 20 --hidden 128 --layers 3 --dropout 0.2 --batch 64 --epochs 100 --patience 15 --lr 0.004 --task classification

#python 10_lstm_train.py --seq_len 20 --hidden 128 --layers 3 --dropout 0.1 --batch 64 --epochs 100 --patience 15 --lr 0.1 --task classification

# ---------- 参数 ----------
parser = argparse.ArgumentParser(description="Complete LSTM pipeline")
# 输入输出目录参数
parser.add_argument('--input_dir', type=str, default='outputs2', help='输入数据目录 (默认: outputs2)')
parser.add_argument('--output_dir', type=str, default='outputs2', help='输出结果目录 (默认: outputs2)')
# 数据路径，可单独指定，也可直接使用默认 outputs 下三分数据
parser.add_argument('--train', type=str, default='train_lstm.csv', help='训练集文件名')
parser.add_argument('--val',   type=str, default='val_lstm.csv',   help='验证集文件名')
parser.add_argument('--test',  type=str, default='test_lstm.csv',  help='测试集文件名')
# 参考 11_comb：新增显式滑窗数据参数（优先级更高）
parser.add_argument('--train_csv', type=str, default=None, help='训练集展平滑窗 CSV（4c_sliding_window 生成的 .csv）')
parser.add_argument('--val_csv',   type=str, default=None, help='验证集展平滑窗 CSV（4c_sliding_window 生成的 .csv）')
parser.add_argument('--test_csv',  type=str, default=None, help='测试集展平滑窗 CSV（4c_sliding_window 生成的 .csv）')
parser.add_argument('--train_np_prefix', type=str, default=None, help='训练集滑窗 NPY 前缀，例如 outputs/4c_slid_comb（自动读取 *_X.npy 和 *_y.npy）')
parser.add_argument('--val_np_prefix',   type=str, default=None, help='验证集滑窗 NPY 前缀，例如 outputs/4c_slid_comb')
parser.add_argument('--test_np_prefix',  type=str, default=None, help='测试集滑窗 NPY 前缀，例如 outputs/4c_slid_comb')
# 新增：故障类型指标数据来源（当 test.csv 无类型列时回退使用）
parser.add_argument('--types_csv', type=str, default='outputs/8_data_feat_sel2lstm.csv', help='含 TWF/HDF/PWF/OSF/RNF 的滑窗展平 CSV')
# 网络结构与训练超参（增加参数别名以兼容用户脚本）
parser.add_argument('--seq_len', '--sequence_length', type=int, default=20, help='序列长度 / 窗口长度')
parser.add_argument('--hidden',  '--hidden_size', type=int, default=128, help='LSTM 隐层神经元数')
parser.add_argument('--layers',  '--num_layers', type=int, default=2, help='LSTM 层数')
parser.add_argument('--dropout', type=float, default=0.2, help='Dropout 比例')
parser.add_argument('--batch',   '--batch_size', type=int, default=64, help='批大小')
parser.add_argument('--epochs',  type=int, default=100, help='最大训练轮数')
parser.add_argument('--patience', type=int, default=15, help='早停耐心值')
parser.add_argument('--lr',      type=float, default=1e-1, help='学习率')
parser.add_argument('--task',    choices=['regression', 'classification'], default='classification', help='任务类型')
parser.add_argument('--class_ratio', type=float, default=None,
                    help='手动设置正负样本比例 pos_weight=neg/pos (若为空则自动计算)')
parser.add_argument('--weight_decay', '--l2_reg', type=float, default=0.0, help='L2 正则系数')
parser.add_argument('--keep_ratio', type=float, default=1.0, help='保留特征比例 (0-1)，基于训练集方差排序')
# LSTM方向性开关：默认启用双向；若需因果/实时预测，可使用 --no_bidirectional 禁用
parser.add_argument('--bidirectional', dest='bidirectional', action='store_true', help='启用双向LSTM')
parser.add_argument('--no_bidirectional', dest='bidirectional', action='store_false', help='禁用双向LSTM（因果/实时）')
parser.set_defaults(bidirectional=True)
# 综合评分S权重：S = w1*ACC + w2*REC + w3*PREC + w4*(1-FPR)
parser.add_argument('--score_w1', type=float, default=0.4, help='综合评分S中Accuracy权重')
parser.add_argument('--score_w2', type=float, default=0.3, help='综合评分S中Recall权重')
parser.add_argument('--score_w3', type=float, default=0.2, help='综合评分S中Precision权重')
parser.add_argument('--score_w4', type=float, default=0.1, help='综合评分S中(1-FPR)权重')
# 新增：训练加速与GPU/AMP选项
parser.add_argument('--amp', action='store_true', help='启用CUDA AMP混合精度')
parser.add_argument('--num_workers', type=int, default=0, help='DataLoader线程数（Windows默认用0避免多进程问题）')
parser.add_argument('--pin_memory', action='store_true', help='启用pin_memory')
parser.add_argument('--persistent_workers', action='store_true', help='启用persistent_workers')
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
os.makedirs(args.output_dir, exist_ok=True)

# 初始化日志记录
logger = setup_logging(args.output_dir, "lstm_train")
log_command_and_args(logger, args)

print(f"综合评分权重: w1={args.score_w1:.3f}, w2={args.score_w2:.3f}, w3={args.score_w3:.3f}, w4={args.score_w4:.3f}")
logger.info(f"综合评分权重: w1={args.score_w1:.3f}, w2={args.score_w2:.3f}, w3={args.score_w3:.3f}, w4={args.score_w4:.3f}")

# ---------- 0. EarlyStopping ----------
class EarlyStopping:
    """提前停止以防过拟合——监控指标越小越好（如 val_loss 或 -val_auc）"""
    def __init__(self, patience=10, delta=0.0, path='outputs2/best_lstm.pth', output_dir='outputs2'):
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
def load_data(path, seq_len, input_dir='outputs2'):
    # 统一前缀：7_final_data
    base_dir = input_dir
    if path.endswith('.npy'):
        X = np.load(os.path.join(base_dir, path.replace('.csv', '_X.npy')))
        y = np.load(os.path.join(base_dir, path.replace('.csv', '_y.npy')))
        # 自动修正 y 的 shape
        if len(y.shape) == 3:
            y = y[:, -1]  # 只取每个窗口最后一个时间步
        if len(y.shape) == 2 and y.shape[1] == 1:
            y = y.squeeze(1)
        w = None
    else:
        # CSV 也统一在 7_final_data 下读取
        csv_path = os.path.join(base_dir, path)
        df = pd.read_csv(csv_path)
        label_col = 'Machine failure' if 'Machine failure' in df.columns else (
            'machine_failure' if 'machine_failure' in df.columns else df.columns[-1])
        # 排除标签、样本权重、时间列和非数值列
        cols = [c for c in df.columns if c not in (label_col, 'sample_weight') 
                and not _is_time_col(c) 
                and not _is_non_numeric_col(c, df)]
        X_full = df[cols].values.astype(float)
        y_full = df[label_col].values.astype(float)
        w_full = df['sample_weight'].values.astype(float) if 'sample_weight' in df.columns else None
        # 滑动窗口
        X, y, w = [], [], [] if w_full is not None else None
        for i in range(len(df) - seq_len):
            X.append(X_full[i:i+seq_len])
            y.append(y_full[i+seq_len])
            if w_full is not None:
                w.append(w_full[i+seq_len])
        X, y = np.array(X), np.array(y)
        if w_full is not None:
            w = np.array(w)
    print('X shape:', X.shape, 'y shape:', y.shape)  # 调试用
    return X, y, w

# ---------- 1. 数据辅助 ----------

def _resolve_path(p: str | None) -> str | None:
    if p is None:
        return None
    if os.path.isabs(p):
        return p
    candidates = [
        os.path.join(args.input_dir, p),
        os.path.join('outputs', p),
        p
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return p

import re

def load_np_prefix(prefix: str):
    prefix = _resolve_path(prefix) or prefix
    x_path = prefix + '_X.npy'
    y_path = prefix + '_y.npy'
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        raise FileNotFoundError(f"未找到滑窗NPY: {x_path} 或 {y_path}")
    X = np.load(x_path)
    y = np.load(y_path)
    if y.ndim > 1:
        y = y.reshape(-1)
    return X, y, None

def _is_flattened_window_csv(df: pd.DataFrame) -> bool:
    return any(re.search(r'_t\d+$', c) for c in df.columns)

def _is_time_col(name: str) -> bool:
    s = str(name).strip().lower().replace('_', ' ').replace('-', ' ')
    return s in ('time stamp', 'timestamp', 'time step', 'timestep')

def _is_fault_type_col(name: str) -> bool:
    """检查是否为故障类型列，避免标签泄漏"""
    s = str(name).strip().upper()
    return s in ('TWF', 'HDF', 'PWF', 'OSF', 'RNF')

def _is_non_numeric_col(name: str, df: pd.DataFrame) -> bool:
    """检查是否为非数值列"""
    # 检查列名是否包含明显的非数值标识
    name_lower = str(name).strip().lower()
    if any(keyword in name_lower for keyword in ['product', 'type', 'id', 'name', 'category']):
        return True
    
    # 检查数据类型
    if name in df.columns:
        dtype = df[name].dtype
        if dtype == 'object' or dtype.name.startswith('string'):
            return True
        
        # 检查是否包含字符串值（如'P-000', 'L'等）
        try:
            sample_values = df[name].dropna().head(10)
            for val in sample_values:
                if isinstance(val, str) and not val.replace('.', '').replace('-', '').replace('+', '').replace('e', '').replace('E', '').isdigit():
                    return True
        except:
            pass
    
    return False

def load_csv_auto(csv_path: str, seq_len: int):
    csv_path = _resolve_path(csv_path) or csv_path
    df = pd.read_csv(csv_path)
    label_col = 'Machine failure' if 'Machine failure' in df.columns else (
        'machine_failure' if 'machine_failure' in df.columns else df.columns[-1])
    has_weight = 'sample_weight' in df.columns
    if _is_flattened_window_csv(df):
        time_steps = sorted({int(m.group(1)) for c in df.columns for m in [re.search(r'_t(\d+)$', c)] if m})
        T = (max(time_steps) + 1) if time_steps else 1
        base_feats = []
        for c in df.columns:
            m = re.search(r'^(.*)_t(\d+)$', c)
            if m:
                base_feats.append(m.group(1))
        base_feats = sorted(list(set([b for b in base_feats if b not in (label_col, 'sample_weight') and not _is_time_col(b) and not _is_fault_type_col(b)])))
        X_slices = []
        for t in range(T):
            cols_t = [f"{b}_t{t}" for b in base_feats]
            slice_t = np.zeros((len(df), len(base_feats)), dtype=np.float32)
            exist_cols = [c for c in cols_t if c in df.columns]
            if exist_cols:
                vals = df[exist_cols].values.astype(np.float32)
                idxs = [i for i,c in enumerate(cols_t) if c in df.columns]
                slice_t[:, idxs] = vals
            X_slices.append(slice_t)
        X = np.stack(X_slices, axis=1)
        y = df[label_col].values.astype(np.float32)
        w = df['sample_weight'].values.astype(np.float32) if has_weight else None
        return X, y, w
    else:
        feature_cols = [c for c in df.columns if c not in (label_col, 'sample_weight') and not _is_time_col(c) and not _is_fault_type_col(c)]
        X_full = df[feature_cols].values.astype(float)
        y_full = df[label_col].values.astype(float)
        w_full = df['sample_weight'].values.astype(float) if has_weight else None
        X, y, w = [], [], [] if w_full is not None else None
        for i in range(len(df) - seq_len):
            X.append(X_full[i:i+seq_len])
            y.append(y_full[i+seq_len])
            if w_full is not None:
                w.append(w_full[i+seq_len])
        X = np.array(X); y = np.array(y)
        if w_full is not None:
            w = np.array(w)
        return X, y, w

# 兼容旧接口与新增参数优先级

def _load_split_from_args(split: str, seq_len: int, input_dir: str):
    np_prefix = getattr(args, f'{split}_np_prefix', None)
    csv_path  = getattr(args, f'{split}_csv', None)
    name      = getattr(args, split, None)
    if np_prefix:
        return load_np_prefix(np_prefix)
    if csv_path:
        return load_csv_auto(csv_path, seq_len)
    return load_data(name, seq_len, input_dir)

# 加载训练/验证/测试数据（含可选 sample_weight）
X_train, y_train, w_train = _load_split_from_args('train', args.seq_len, args.input_dir)
X_val,   y_val,   w_val   = _load_split_from_args('val',   args.seq_len, args.input_dir)
X_test,  y_test,  w_test  = _load_split_from_args('test',  args.seq_len, args.input_dir)

# 强制转为 numpy 数组，防止后续 shape/reshape 报错
X_train = np.array(X_train); y_train = np.array(y_train)
X_val = np.array(X_val); y_val = np.array(y_val)
X_test = np.array(X_test); y_test = np.array(y_test)
# 权重可为空
w_train = None if w_train is None else np.array(w_train, dtype=np.float32)
w_val = None if w_val is None else np.array(w_val, dtype=np.float32)
w_test = None if w_test is None else np.array(w_test, dtype=np.float32)

# === 输入维度 ===
if X_train.ndim == 3:
    input_size = X_train.shape[2]
else:
    input_size = X_train.shape[1]

# === 特征保留比例（keep_ratio） ===
try:
    kr = float(args.keep_ratio) if hasattr(args, 'keep_ratio') else 1.0
    if 0.0 < kr < 1.0:
        if X_train.ndim == 3:
            B0, T0, F0 = X_train.shape
            X_flat = X_train.reshape(-1, F0)
        else:
            F0 = X_train.shape[1]
            X_flat = X_train
        keep_n = max(1, int(round(F0 * kr)))
        variances = np.var(X_flat, axis=0)
        top_idx = np.argsort(variances)[::-1][:keep_n]
        top_idx = np.sort(top_idx)
        if X_train.ndim == 3:
            X_train = X_train[:, :, top_idx]
            X_val   = X_val[:, :, top_idx]
            X_test  = X_test[:, :, top_idx]
        else:
            X_train = X_train[:, top_idx]
            X_val   = X_val[:, top_idx]
            X_test  = X_test[:, top_idx]
        print(f"Keep ratio启用: 保留 {keep_n}/{F0} 个特征 (方差排序)")
    else:
        print("Keep ratio未启用或无效，使用全部特征")
except Exception as e:
    print(f"Keep ratio处理失败: {e}，将使用全部特征")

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
joblib.dump(scaler, os.path.join(args.output_dir, 'lstm_scaler.pkl'))

# ---------- 3. DataLoader ----------
def to_loader(x, y, batch, shuffle=False):
    return DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32),
                                    torch.tensor(y, dtype=torch.float32)),
                      batch_size=batch, shuffle=shuffle,
                      num_workers=args.num_workers,
                      pin_memory=args.pin_memory,
                      persistent_workers=(args.num_workers>0 and args.persistent_workers))

from torch.utils.data import WeightedRandomSampler
if args.task == 'classification':
    if w_train is not None and np.all(w_train > 0):
        sample_weights = w_train
    else:
        sample_weights = np.where(y_train == 1, pos_weight.item(), 1.0)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    if w_train is not None:
        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                                                torch.tensor(y_train, dtype=torch.float32),
                                                torch.tensor(w_train, dtype=torch.float32)),
                                  batch_size=args.batch, sampler=sampler,
                                  num_workers=args.num_workers,
                                  pin_memory=args.pin_memory,
                                  persistent_workers=(args.num_workers>0 and args.persistent_workers))
    else:
        train_loader = DataLoader(TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                                                torch.tensor(y_train, dtype=torch.float32)),
                                  batch_size=args.batch, sampler=sampler,
                                  num_workers=args.num_workers,
                                  pin_memory=args.pin_memory,
                                  persistent_workers=(args.num_workers>0 and args.persistent_workers))
else:
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32),
                                            torch.tensor(y_train, dtype=torch.float32)),
                              batch_size=args.batch, shuffle=True,
                              num_workers=args.num_workers,
                              pin_memory=args.pin_memory,
                              persistent_workers=(args.num_workers>0 and args.persistent_workers))
# 验证/测试加载器（若存在 sample_weight 一并传递）
if w_val is not None:
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32),
                                          torch.tensor(y_val, dtype=torch.float32),
                                          torch.tensor(w_val, dtype=torch.float32)),
                            batch_size=args.batch, shuffle=False,
                            num_workers=args.num_workers,
                            pin_memory=args.pin_memory,
                            persistent_workers=(args.num_workers>0 and args.persistent_workers))
else:
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32),
                                          torch.tensor(y_val, dtype=torch.float32)),
                            batch_size=args.batch, shuffle=False,
                            num_workers=args.num_workers,
                            pin_memory=args.pin_memory,
                            persistent_workers=(args.num_workers>0 and args.persistent_workers))
if w_test is not None:
    test_loader  = DataLoader(TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32),
                                           torch.tensor(y_test, dtype=torch.float32),
                                           torch.tensor(w_test, dtype=torch.float32)),
                             batch_size=args.batch, shuffle=False,
                             num_workers=args.num_workers,
                             pin_memory=args.pin_memory,
                             persistent_workers=(args.num_workers>0 and args.persistent_workers))
else:
    test_loader  = DataLoader(TensorDataset(torch.tensor(X_test_scaled, dtype=torch.float32),
                                           torch.tensor(y_test, dtype=torch.float32)),
                             batch_size=args.batch, shuffle=False,
                             num_workers=args.num_workers,
                             pin_memory=args.pin_memory,
                             persistent_workers=(args.num_workers>0 and args.persistent_workers))
# ---------- 4. 模型 ----------
class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, task, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        self.dropout_layer = nn.Dropout(dropout)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(out_dim)
        self.fc = nn.Linear(out_dim, 1)
        self.task = task  # 'regression' or 'classification'

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.norm(out)
        out = self.dropout_layer(out)
        out = self.fc(out)
        return out.squeeze()

model = BiLSTM(F, args.hidden, args.layers, args.dropout, args.task, args.bidirectional).to(device)

# ---------- 5. 损失/优化 ----------
if args.task == 'classification':
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
else:
    criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

# ---------- 6. 早停 & 调度 ----------
os.makedirs(args.output_dir, exist_ok=True)
ckpt_path = os.path.join(args.output_dir, f'best_lstm_{"bi" if args.bidirectional else "uni"}.pth')
early_stopping = EarlyStopping(args.patience, path=ckpt_path, output_dir=args.output_dir)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=5)

# === 修复：初始化 AUC 记录，避免 NameError ===
best_auc = 0.0

# ---------- 7. 训练 ----------
scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
for epoch in range(args.epochs):
    model.train()
    train_loss = 0
    for batch in train_loader:
        xb, yb = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        wb = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=args.amp):
            logits = model(xb)
            if args.task == 'classification':
                loss_vec = criterion(logits, yb)
                loss = (loss_vec.view(-1) * wb.view(-1)).mean() if wb is not None else loss_vec.mean()
            else:
                loss = criterion(logits, yb)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            xb, yb = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            wb = batch[2].to(device, non_blocking=True) if len(batch) > 2 else None
            with torch.amp.autocast('cuda', enabled=args.amp):
                logits = model(xb)
                if args.task == 'classification':
                    loss_vec = criterion(logits, yb)
                    loss = (loss_vec.view(-1) * wb.view(-1)).mean() if wb is not None else loss_vec.mean()
                else:
                    loss = criterion(logits, yb)
            val_loss += loss.item()
    val_loss /= len(val_loader)
    
    # —— 验证阶段计算 AUC ——
    if args.task == 'classification':
        # 计算 AUC
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                xb, yb = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
                with torch.amp.autocast('cuda', enabled=args.amp):
                    prob = torch.sigmoid(model(xb))
                all_probs.extend(prob.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())
        # 指标计算
        val_probs = np.array(all_probs)
        val_labels = np.array(all_labels)
        val_pred = (val_probs > 0.5).astype(int)
        acc = accuracy_score(val_labels, val_pred)
        prec = precision_score(val_labels, val_pred, zero_division=0)
        rec = recall_score(val_labels, val_pred, zero_division=0)
        f1 = f1_score(val_labels, val_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(val_labels, val_pred, labels=[0,1]).ravel()
        fpr = fp / (fp + tn + 1e-9)
        val_auc = roc_auc_score(val_labels, val_probs)
        S = args.score_w1*acc + args.score_w2*rec + args.score_w3*prec + args.score_w4*(1 - fpr)
        
        # 详细的验证指标记录
        detailed_msg = f"Epoch {epoch+1:03d} | Train {train_loss:.4f} | ValLoss {val_loss:.4f} | ACC {acc:.4f} | PREC {prec:.4f} | REC {rec:.4f} | F1 {f1:.4f} | AUC {val_auc:.4f} | FPR {fpr:.4f} | S {S:.4f}"
        print(detailed_msg)
        logger.info(detailed_msg)
        
        # 以 AUC 触发早停/调度
        early_stopping(-val_auc, model)
        scheduler.step(val_auc)
        if val_auc > best_auc:
            best_auc = val_auc
            logger.info(f"新的最佳验证AUC: {best_auc:.4f}")
    else:
        print(f"Epoch {epoch+1:03d} | Train {train_loss:.4f} | Val {val_loss:.4f}")
        early_stopping(val_loss, model)
        scheduler.step(-val_loss)

    if early_stopping.early_stop:
        stop_msg = "Early stopping triggered."
        print(stop_msg)
        logger.info(stop_msg)
        break

# ---------- 8. 评估 ----------
best_ckpt = ckpt_path
if os.path.exists(best_ckpt):
    state = torch.load(best_ckpt, map_location='cpu')
    model_state = model.state_dict()
    compatible_state = {k: v for k, v in state.items() if k in model_state and model_state[k].shape == v.shape}
    load_res = model.load_state_dict(compatible_state, strict=False)
    print(f"加载检查点：{best_ckpt} | 覆盖参数数：{len(compatible_state)} | 缺失：{len(load_res.missing_keys)} | 额外：{len(load_res.unexpected_keys)}")
else:
    print(f"未找到检查点 {best_ckpt} ，跳过加载并使用当前模型参数。")
model.eval()
with torch.no_grad():
    with torch.amp.autocast('cuda', enabled=args.amp):
        preds = torch.sigmoid(model(torch.tensor(X_test_scaled, dtype=torch.float32).to(device, non_blocking=True))).cpu().numpy()

if args.task == 'classification':
        pred_cls = (preds > 0.5).astype(int)
        # 详细报告
        print(classification_report(y_test, pred_cls, zero_division=0))
        # 一致的测试集多指标打印（与11_comb风格对齐）
        acc = accuracy_score(y_test, pred_cls)
        prec = precision_score(y_test, pred_cls, zero_division=0)
        rec = recall_score(y_test, pred_cls, zero_division=0)
        f1 = f1_score(y_test, pred_cls, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_test, pred_cls, labels=[0,1]).ravel()
        fpr_val = fp / (fp + tn + 1e-9)
        auc = roc_auc_score(y_test, preds)
        S_test = args.score_w1*acc + args.score_w2*rec + args.score_w3*prec + args.score_w4*(1 - fpr_val)
        
        # 记录测试集性能指标到日志
        metrics_msg = f"测试集指标 | ACC {acc:.4f} | PREC {prec:.4f} | REC {rec:.4f} | F1 {f1:.4f} | AUC {auc:.4f} | FPR {fpr_val:.4f} | S {S_test:.4f}"
        print(metrics_msg)
        logger.info(metrics_msg)
        
        # ROC 可视化
        plt.figure(figsize=(8, 6))
        fpr, tpr, _ = roc_curve(y_test, preds)
        plt.plot(fpr, tpr, label=f'ROC曲线 (AUC={auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='随机')
        plt.xlabel('假阳性率 (FPR)')
        plt.ylabel('真正率 (TPR)')
        plt.title('LSTM 模型 ROC曲线')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 添加时间戳的ROC图命名
        timestamp = get_timestamp()
        roc_path = os.path.join(args.output_dir, f'roc_curve_{timestamp}.png')
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        # 保存清洁版本
        roc_clean_path = os.path.join(args.output_dir, f'roc_curve_clean_{timestamp}.png')
        Image.open(roc_path).save(roc_clean_path, icc_profile=None)
        
        # 记录ROC图保存信息
        logger.info(f"ROC曲线图已保存: {roc_path}")
        logger.info(f"清洁版ROC曲线图已保存: {roc_clean_path}")
        roc_clean_path = os.path.join(args.output_dir, 'roc_curve_clean.png')
        Image.open(roc_path).save(roc_clean_path, icc_profile=None)
        
        # === 不同故障类型预测性能指标 ===
        try:
            import os
            import pandas as pd
            from sklearn.metrics import accuracy_score, recall_score, confusion_matrix
            test_csv_path = os.path.join(args.input_dir, args.test)
            df_test = pd.read_csv(test_csv_path)
            type_cols = ['TWF','HDF','PWF','OSF','RNF','Machine failure']
            available_types = [c for c in type_cols if c in df_test.columns]
            if not available_types:
                print('⚠️ 测试集不含故障类型列，改用 types_csv 回退评估。')
                types_path = args.types_csv if os.path.isabs(args.types_csv) else os.path.join(os.getcwd(), args.types_csv)
                if not os.path.exists(types_path):
                    raise FileNotFoundError(f"找不到类型数据源: {types_path}")
                df_types = pd.read_csv(types_path)
                import re
                def max_t(prefix):
                    ts = []
                    for col in df_types.columns:
                        if col.startswith(f'{prefix}_t'):
                            try:
                                ts.append(int(col.split('_t')[-1]))
                            except ValueError:
                                pass
                    return max(ts) if ts else None
                results = []
                y_pred = pred_cls  # 与窗口对齐的预测
                # 基于 UDI_t* 列将 df_test 对齐到 df_types 以获取类型标签；若失败则二级回退到 types-only 滑窗评估
                udi_cols_test = [c for c in df_test.columns if c.startswith('UDI_t')]
                if not udi_cols_test:
                    print('未找到 UDI_t* 列用于对齐，改用 types-only 滑窗评估。')
                else:
                    udi_col = udi_cols_test[0]
                    import re
                    # 从 UDI 列名中提取时间步索引，例如 'UDI_t22' -> 22
                    m = re.search(r'UDI_t(\d+)$', udi_col)
                    last_t = int(m.group(1)) if m else None
                    if last_t is None or f'UDI_t{last_t}' not in df_types.columns:
                        print('未能从 UDI 列中解析时间步索引，改用 types-only 滑窗评估。')
                    else:
                        # 一次性按相同的 UDI_tN 左连接各故障类型标签
                        df_test[udi_col] = df_test[udi_col].astype(str)
                        df_types[udi_col] = df_types[udi_col].astype(str)
                        df_map = pd.merge(
                            df_test[[udi_col]],
                            df_types[[udi_col] + [f'{t}_t{last_t}' for t in type_cols]],
                            on=udi_col, how='left'
                        )
                        # 针对每个类型计算指标
                        for t in type_cols:
                            col = f'{t}_t{last_t}'
                            if col not in df_map.columns:
                                continue
                            y_true = pd.to_numeric(df_map[col], errors='coerce').fillna(0).astype(int).values[args.seq_len:]
                            if len(y_true) != len(y_pred):
                                print(f'⚠️ 类型 {t} 标签长度与预测不一致，跳过。')
                                continue
                            acc = float(accuracy_score(y_true, y_pred))
                            rec = float(recall_score(y_true, y_pred, zero_division=0))
                            prec = float(precision_score(y_true, y_pred, zero_division=0))
                            f1 = float(f1_score(y_true, y_pred, zero_division=0))
                            cm = confusion_matrix(y_true, y_pred, labels=[0,1])
                            tn, fp, fn, tp = cm.ravel()
                            fpr_val = float(fp / (fp + tn + 1e-9))
                            # 计算特异性 (Specificity = TN / (TN + FP))
                            specificity = float(tn / (tn + fp + 1e-9))
                            # 计算NPV (Negative Predictive Value = TN / (TN + FN))
                            npv = float(tn / (tn + fn + 1e-9))
                            # 计算AUC (如果有足够的正负样本)
                            try:
                                if len(np.unique(y_true)) > 1:
                                    auc = float(roc_auc_score(y_true, y_pred))
                                else:
                                    auc = 0.0
                            except:
                                auc = 0.0
                            
                            results.append({
                                'fault_type': t,
                                'sample_size': int(np.sum(y_true)),
                                'positive_samples': int(np.sum(y_true)),
                                'negative_samples': int(len(y_true) - np.sum(y_true)),
                                'accuracy': acc,
                                'precision': prec,
                                'recall': rec,
                                'f1_score': f1,
                                'specificity': specificity,
                                'npv': npv,
                                'auc': auc,
                                'false_alarm_rate': fpr_val,
                                'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)
                            })
                    # 二级回退：若 UDI 对齐没有得到有效结果或样本数为零，则改用 types-only 滑窗评估
                    if len(results) == 0 or sum(r.get('sample_size', 0) for r in results) == 0:
                        print('类型对齐未成功或样本为零，改用 types-only 滑窗评估。')
                        def max_t(prefix):
                            ts = []
                            for col in df_types.columns:
                                if col.startswith(f'{prefix}_t'):
                                    try:
                                        ts.append(int(col.split('_t')[-1]))
                                    except ValueError:
                                        pass
                                return max(ts) if ts else None
                            max_t_time = max_t('Time step')
                            max_t_udi = max_t('UDI')
                            if max_t_time is None or max_t_udi is None:
                                raise ValueError('types_csv 中未找到 Time step_t* 或 UDI_t* 列')
                            sel_idx = list(range(max_t_time - args.seq_len + 1, max_t_time + 1))
                            X_seq_types = np.stack([
                                np.stack([df_types[f'Time step_t{i}'].values.astype(np.float32),
                                          df_types[f'UDI_t{i}'].values.astype(np.float32)], axis=1)
                                for i in sel_idx
                            ], axis=1)  # (B, seq_len, 2)
                            std = joblib.load(os.path.join(args.output_dir, 'lstm_scaler.pkl'))
                            Bt, Tt, Ft = X_seq_types.shape
                            X_types_scaled = std.transform(X_seq_types.reshape(-1, Ft)).reshape(Bt, Tt, Ft)
                            with torch.no_grad():
                                preds_types = torch.sigmoid(model(torch.tensor(X_types_scaled, dtype=torch.float32).to(device))).cpu().numpy()
                            y_pred2 = (preds_types > 0.5).astype(int)
                            for t in type_cols:
                                tmax = max_t(t)
                                if tmax is None:
                                    continue
                                y_true = df_types[f'{t}_t{tmax}'].fillna(0).astype(int).values
                                acc = float(accuracy_score(y_true, y_pred2))
                            rec = float(recall_score(y_true, y_pred2, zero_division=0))
                            prec = float(precision_score(y_true, y_pred2, zero_division=0))
                            f1 = float(f1_score(y_true, y_pred2, zero_division=0))
                            cm = confusion_matrix(y_true, y_pred2, labels=[0,1])
                            tn, fp, fn, tp = cm.ravel()
                            fpr_val = float(fp / (fp + tn + 1e-9))
                            # 计算特异性 (Specificity = TN / (TN + FP))
                            specificity = float(tn / (tn + fp + 1e-9))
                            # 计算NPV (Negative Predictive Value = TN / (TN + FN))
                            npv = float(tn / (tn + fn + 1e-9))
                            # 计算AUC (如果有足够的正负样本)
                            try:
                                if len(np.unique(y_true)) > 1:
                                    auc = float(roc_auc_score(y_true, y_pred2))
                                else:
                                    auc = 0.0
                            except:
                                auc = 0.0
                            
                            results.append({
                                'fault_type': t,
                                'sample_size': int(np.sum(y_true)),
                                'positive_samples': int(np.sum(y_true)),
                                'negative_samples': int(len(y_true) - np.sum(y_true)),
                                'accuracy': acc,
                                'precision': prec,
                                'recall': rec,
                                'f1_score': f1,
                                'specificity': specificity,
                                'npv': npv,
                                'auc': auc,
                                'false_alarm_rate': fpr_val,
                                'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)
                            })
                    else:
                        results = []
                        y_pred = pred_cls  # 与窗口对齐的预测
                        for t in available_types:
                                y_true = df_test[t].values[args.seq_len:]
                                if len(y_true) != len(y_pred):
                                    print(f'⚠️ 类型 {t} 标签长度与预测不一致，跳过。')
                                    continue
                                acc = float(accuracy_score(y_true, y_pred))
                                rec = float(recall_score(y_true, y_pred, zero_division=0))
                                prec = float(precision_score(y_true, y_pred, zero_division=0))
                                f1 = float(f1_score(y_true, y_pred, zero_division=0))
                                cm = confusion_matrix(y_true, y_pred, labels=[0,1])
                                tn, fp, fn, tp = cm.ravel()
                                fpr_val = float(fp / (fp + tn + 1e-9))
                                # 计算特异性 (Specificity = TN / (TN + FP))
                                specificity = float(tn / (tn + fp + 1e-9))
                                # 计算NPV (Negative Predictive Value = TN / (TN + FN))
                                npv = float(tn / (tn + fn + 1e-9))
                                # 计算AUC (如果有足够的正负样本)
                                try:
                                    if len(np.unique(y_true)) > 1:
                                        auc = float(roc_auc_score(y_true, y_pred))
                                    else:
                                        auc = 0.0
                                except:
                                    auc = 0.0
                                
                                results.append({
                                    'fault_type': t,
                                    'sample_size': int(np.sum(y_true)),
                                    'positive_samples': int(np.sum(y_true)),
                                    'negative_samples': int(len(y_true) - np.sum(y_true)),
                                    'accuracy': acc,
                                    'precision': prec,
                                    'recall': rec,
                                    'f1_score': f1,
                                    'specificity': specificity,
                                    'npv': npv,
                                    'auc': auc,
                                    'false_alarm_rate': fpr_val,
                                    'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn)
                                })
                        metrics_df = pd.DataFrame(results)
                        metrics_path = os.path.join(args.output_dir, 'lstm_fault_type_metrics.csv')
                        metrics_df.to_csv(metrics_path, index=False, encoding='utf-8-sig')
                        print('\n=== 不同故障类型预测性能指标 ===')
                        print(metrics_df.to_string(index=False))
                        # 创建更全面的性能指标可视化
                        # 图1: 主要性能指标对比
                        plt.figure(figsize=(15, 10))
                        
                        # 子图1: 准确率、精确率、召回率、F1分数
                        plt.subplot(2, 2, 1)
                        x = np.arange(len(metrics_df))
                        w = 0.2
                        plt.bar(x - 1.5*w, metrics_df['accuracy'], width=w, label='准确率', alpha=0.8)
                        plt.bar(x - 0.5*w, metrics_df['precision'], width=w, label='精确率', alpha=0.8)
                        plt.bar(x + 0.5*w, metrics_df['recall'], width=w, label='召回率', alpha=0.8)
                        plt.bar(x + 1.5*w, metrics_df['f1_score'], width=w, label='F1分数', alpha=0.8)
                        plt.xticks(x, metrics_df['fault_type'], rotation=45)
                        plt.ylim(0, 1.0)
                        plt.title('主要性能指标对比')
                        plt.ylabel('指标值')
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        
                        # 子图2: 特异性、NPV、AUC
                        plt.subplot(2, 2, 2)
                        plt.bar(x - w, metrics_df['specificity'], width=w, label='特异性', alpha=0.8)
                        plt.bar(x, metrics_df['npv'], width=w, label='NPV', alpha=0.8)
                        plt.bar(x + w, metrics_df['auc'], width=w, label='AUC', alpha=0.8)
                        plt.xticks(x, metrics_df['fault_type'], rotation=45)
                        plt.ylim(0, 1.0)
                        plt.title('扩展性能指标')
                        plt.ylabel('指标值')
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        
                        # 子图3: 样本分布
                        plt.subplot(2, 2, 3)
                        plt.bar(x - w/2, metrics_df['positive_samples'], width=w, label='正样本', alpha=0.8)
                        plt.bar(x + w/2, metrics_df['negative_samples'], width=w, label='负样本', alpha=0.8)
                        plt.xticks(x, metrics_df['fault_type'], rotation=45)
                        plt.title('样本分布')
                        plt.ylabel('样本数量')
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        
                        # 子图4: 混淆矩阵指标
                        plt.subplot(2, 2, 4)
                        plt.bar(x - 1.5*w, metrics_df['TP'], width=w, label='TP', alpha=0.8)
                        plt.bar(x - 0.5*w, metrics_df['FP'], width=w, label='FP', alpha=0.8)
                        plt.bar(x + 0.5*w, metrics_df['TN'], width=w, label='TN', alpha=0.8)
                        plt.bar(x + 1.5*w, metrics_df['FN'], width=w, label='FN', alpha=0.8)
                        plt.xticks(x, metrics_df['fault_type'], rotation=45)
                        plt.title('混淆矩阵指标')
                        plt.ylabel('数量')
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        
                        fig_path = os.path.join(args.output_dir, 'lstm_fault_type_metrics_comprehensive.png')
                        plt.tight_layout()
                        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
                        plt.close()
                        
                        # 创建简化版本（保持原有格式兼容性）
                        plt.figure(figsize=(12,6))
                        x = np.arange(len(metrics_df))
                        w = 0.15
                        plt.bar(x - 2*w, metrics_df['accuracy'], width=w, label='准确率', alpha=0.8)
                        plt.bar(x - w, metrics_df['precision'], width=w, label='精确率', alpha=0.8)
                        plt.bar(x, metrics_df['recall'], width=w, label='召回率', alpha=0.8)
                        plt.bar(x + w, metrics_df['f1_score'], width=w, label='F1分数', alpha=0.8)
                        plt.bar(x + 2*w, metrics_df['false_alarm_rate'], width=w, label='误报率', alpha=0.8)
                        plt.xticks(x, metrics_df['fault_type'])
                        plt.ylim(0, 1.0)
                        plt.title('不同故障类型预测性能（LSTM）')
                        plt.ylabel('指标值')
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        fig_path_simple = os.path.join(args.output_dir, 'lstm_fault_type_metrics.png')
                        plt.tight_layout()
                        plt.savefig(fig_path_simple, dpi=300, bbox_inches='tight')
                        plt.close()
                        # 业务建议提示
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
            print(f'按故障类型评估失败：{e}')
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            print("RMSE:", rmse)