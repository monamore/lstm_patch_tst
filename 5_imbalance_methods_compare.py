#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Compare imbalance handling methods with 5-fold CV on XGBoost:
- None (baseline)
- Weighted loss (scale_pos_weight)
- SMOTE
- SMOTE + Weighted loss

Outputs:
- outputs/imbalance_methods_compare.csv: method, recall_mean, recall_std, fpr_mean, fpr_std, train_time_sec_mean
- outputs/smote_params.txt: rationale and settings used
- outputs/smote_torque_overlap.png: overlay of torque feature distribution (minority before/after SMOTE)

Assumptions:
- Data: outputs/4_data_feature_selected.csv, last column is label, 1=fault.
- Torque column index is 3 (0-based) commonly in ai4i2020 pipelines.
"""
import os
import time
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
from sklearn.metrics import recall_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import TomekLinks
import argparse

warnings.filterwarnings("ignore")
BASE_DIR = os.path.dirname(__file__)
OUT_DIR = os.path.join(BASE_DIR, 'outputs')
DATA_PATH = os.path.join(OUT_DIR, '5a_data_timestampLstm.csv')


def _detect_label_col(df: pd.DataFrame) -> str:
    for cand in ['Machine failure', 'machine_failure', 'label']:
        if cand in df.columns:
            return cand
    # fallback: try last boolean-like/int binary column
    for col in reversed(df.columns):
        s = pd.to_numeric(df[col], errors='coerce')
        if s.dropna().isin([0,1]).all():
            return col
    return df.columns[-1]

def _is_time_col(name: str, series: pd.Series = None) -> bool:
    n = str(name).strip().lower()
    if 'time step' in n:
        return False
    keys = ['timestamp', 'time stamp', 'time_stamp', 'datetime', 'date']
    if any(k in n for k in keys):
        return True
    if series is not None and (pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series)):
        try:
            pd.to_datetime(series.dropna().iloc[:50], errors='raise')
            return True
        except Exception:
            return False
    return False

def load_xy(path: str):
    """Load csv; drop time stamp and non-numeric; detect label column."""
    df = pd.read_csv(path)
    label_col = _detect_label_col(df)
    # drop time-like columns
    drop_cols = [c for c in df.columns if _is_time_col(c, df[c] if c in df.columns else None)]
    # also drop known discrete label columns from features
    discrete_labs = [c for c in ['TWF','HDF','PWF','OSF','RNF'] if c in df.columns]
    use_cols = [c for c in df.columns if c not in drop_cols + [label_col] + discrete_labs]
    # keep numeric-only
    num_mask = [pd.api.types.is_numeric_dtype(df[c]) for c in use_cols]
    feature_cols = [c for c, m in zip(use_cols, num_mask) if m]
    X = df[feature_cols].to_numpy()
    y = pd.to_numeric(df[label_col], errors='coerce').fillna(0).astype(int).values
    # logging
    print(f"🧹 已忽略时间列: {drop_cols or []}; 使用数值特征列数: {len(feature_cols)}")
    return X, y, feature_cols

def _detect_label_cols(df: pd.DataFrame):
    labels = []
    # 主标签优先
    if 'Machine failure' in df.columns:
        labels.append('Machine failure')
    elif 'machine_failure' in df.columns:
        labels.append('machine_failure')
    elif 'label' in df.columns:
        labels.append('label')
    # 故障类型标签
    for c in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']:
        if c in df.columns:
            labels.append(c)
    # 去重但保序
    seen = set()
    ordered = []
    for c in labels:
        if c not in seen:
            ordered.append(c)
            seen.add(c)
    return ordered


def fold_metrics(X, y, method: str, k_neighbors: int, seed: int = 42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    recalls, fprs, train_times = [], [], []
    pos = int(np.sum(y==1)); neg = int(np.sum(y==0))
    spw = (neg/pos) if pos>0 else 1.0
    for tr_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        if 'SMOTE' in method:
            sm = SMOTE(k_neighbors=max(1, min(k_neighbors, int(np.sum(y_tr==1))-1)), random_state=seed)
            X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
        elif 'ADASYN' in method:
            ada = ADASYN(n_neighbors=max(1, min(k_neighbors, int(np.sum(y_tr==1))-1)), random_state=seed)
            X_tr, y_tr = ada.fit_resample(X_tr, y_tr)
        elif 'Tomek' in method:
            tl = TomekLinks()
            X_tr, y_tr = tl.fit_resample(X_tr, y_tr)
        use_spw = ('Weighted' in method)
        clf = XGBClassifier(
            objective='binary:logistic',
            n_estimators=600,
            learning_rate=0.1,
            max_depth=6,
            min_child_weight=1.0,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.0,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=seed,
            scale_pos_weight=(spw if use_spw else 1.0),
            eval_metric='auc'
        )
        t0 = time.time()
        clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        train_times.append(time.time() - t0)
        y_proba = clf.predict_proba(X_val)[:,1]
        y_pred = (y_proba >= 0.5).astype(int)
        recalls.append(recall_score(y_val, y_pred, pos_label=1))
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
        fprs.append(fp / (fp + tn + 1e-9))
    return float(np.mean(recalls)), float(np.std(recalls)), float(np.mean(fprs)), float(np.std(fprs)), float(np.mean(train_times))


def plot_label_balance_before_after(y_before, y_after):
    """Bar chart comparing label distribution before and after resampling.

    Parameters
    ----------
    y_before : array-like
        Original labels.
    y_after : array-like
        Labels after resampling (e.g., SMOTE/ADASYN).
    """
    labels = ['正常 (0)', '故障 (1)']
    counts_before = [np.sum(y_before == 0), np.sum(y_before == 1)]
    counts_after = [np.sum(y_after == 0), np.sum(y_after == 1)]

    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(5,4))
    plt.bar(x - width/2, counts_before, width, label='处理前')
    plt.bar(x + width/2, counts_after, width, label='处理后')
    plt.ylabel('样本数量')
    plt.title('machine_failure 类别样本数量对比')
    plt.xticks(x, labels)
    for i, v in enumerate(counts_before):
        plt.text(x[i]-0.25, v + max(counts_before+counts_after)*0.01, str(v))
    for i, v in enumerate(counts_after):
        plt.text(x[i]+0.1, v + max(counts_before+counts_after)*0.01, str(v))
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'smote_label_balance.png'), dpi=150)
    plt.close()

def _find_torque_idx(feature_cols):
    for i, c in enumerate(feature_cols):
        lc = str(c).lower()
        if 'torque' in lc or '扭矩' in lc:
            return i
    return None

def plot_smote_torque_overlap(X, y, feature_cols, k_neighbors: int, seed: int = 42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(skf.split(X, y))
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    sm = SMOTE(k_neighbors=max(1, min(k_neighbors, int(np.sum(y_tr==1))-1)), random_state=seed)
    X_res, y_res = sm.fit_resample(X_tr, y_tr)
    t_idx = _find_torque_idx(feature_cols)
    if t_idx is None:
        print("⚠️ 未找到 Torque 列，跳过重叠可视化（smote_torque_overlap.png）。")
        return
    t_orig = X_tr[y_tr==1, t_idx]
    t_res = X_res[y_res==1, t_idx]
    # New: also plot label balance bar chart
    plot_label_balance_before_after(y_tr, y_res)
    plt.figure(figsize=(6,4))
    plt.hist(t_orig, bins=30, alpha=0.6, label='原始故障样本', density=True)
    plt.hist(t_res, bins=30, alpha=0.6, label='SMOTE后故障样本', density=True)
    plt.xlabel('Torque 特征值')
    plt.ylabel('密度')
    plt.title('SMOTE 合成样本与真实样本分布重叠度（Torque）')
    plt.legend()
    plt.grid(True, alpha=0.3)
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUT_DIR, 'smote_torque_overlap.png'), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    # 构造特征（保持所有数值特征；仅忽略时间列与离散标签列）
    X, _, feature_cols = load_xy(DATA_PATH)
    # 读取原始df以获取多个标签列
    df = pd.read_csv(DATA_PATH)
    target_cols = _detect_label_cols(df)
    parser = argparse.ArgumentParser(description="类别不平衡方法对比 (SMOTE/ADASYN/Tomek 等)")
    parser.add_argument('--k', type=int, default=None,
                        help='手动指定 SMOTE/ADASYN 的 k_neighbors (默认根据少数类样本数自动推断)')
    args = parser.parse_args()

    rows = []
    # 针对每个目标标签分别评估
    for target in target_cols:
        y = pd.to_numeric(df[target], errors='coerce').fillna(0).astype(int).values
        pos = int(np.sum(y == 1))
        neg = int(np.sum(y == 0))
        # -------- k_neighbors 策略（每个标签单独计算） --------
        if args.k is not None and args.k > 0:
            k_neighbors = min(args.k, max(1, pos - 1))
            if k_neighbors != args.k:
                warnings.warn(f"⚠️ [{target}] 指定的 k={args.k} 大于少数类样本数-1，已自动调整为 {k_neighbors}")
        else:
            k_neighbors = 5 if pos >= 6 else max(1, pos - 1)

        for method in ['Baseline', 'Weighted', 'SMOTE', 'SMOTE+Weighted', 'ADASYN', 'ADASYN+Weighted', 'Tomek', 'Tomek+Weighted']:
            r_mean, r_std, f_mean, f_std, t_mean = fold_metrics(X, y, method, k_neighbors)
            rows.append({
                'target': target,
                'pos': pos,
                'neg': neg,
                'method': method,
                'recall_mean': round(r_mean, 6),
                'recall_std': round(r_std, 6),
                'fpr_mean': round(f_mean, 6),
                'fpr_std': round(f_std, 6),
                'train_time_sec_mean': round(t_mean, 3)
            })
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'imbalance_methods_compare.csv'), index=False)
    # save rationale
    rationale = (
        f"数据集中故障样本数为 {pos}，正常样本数为 {neg}。\n"
        f"选择 SMOTE 的 k_neighbors={k_neighbors}：当少数类样本较少（如≈339），过大的 k 容易跨类或引入噪声；"
        "一般取 5 可在保证近邻可靠性的同时增加多样性，避免生成离群样本。\n"
        "同时在 'SMOTE+Weighted' 组合中，scale_pos_weight 使用原始类比，进一步提升故障召回，控制误报。\n"
    )
    # 记录 rationale（追加写入）
    with open(os.path.join(OUT_DIR, 'smote_params.txt'), 'a', encoding='utf-8') as f:
        f.write(rationale)
        for row in rows:
            if row['method'] in ['SMOTE', 'SMOTE+Weighted']:
                f.write(f"target={row['target']}, pos={row['pos']}, neg={row['neg']}, k_neighbors=auto_or_{args.k}\n")
    # 扭矩重叠图：优先使用 Machine failure 标签；若无则取第一个标签
    if len(target_cols) > 0:
        main_tgt = 'Machine failure' if 'Machine failure' in target_cols else target_cols[0]
        y_main = pd.to_numeric(df[main_tgt], errors='coerce').fillna(0).astype(int).values
        # 使用该标签计算的 k_neighbors
        pos_main = int(np.sum(y_main == 1))
        k_main = (min(args.k, max(1, pos_main - 1)) if (args.k is not None and args.k > 0) else (5 if pos_main >= 6 else max(1, pos_main - 1)))
        plot_smote_torque_overlap(X, y_main, feature_cols, k_main)
    print('Saved:', os.path.join(OUT_DIR, 'imbalance_methods_compare.csv'))
    print('Saved:', os.path.join(OUT_DIR, 'smote_params.txt'))
    print('Saved:', os.path.join(OUT_DIR, 'smote_torque_overlap.png'))

if __name__ == '__main__':
    main()