"""
17_quick_timestamp_eval.py
===========================
快速验证“生成时间戳”的四个场景对模型性能（验证集 AUC、F1）的影响。

场景定义（默认路径）：
  - 场景一：数据识别后（outputs/1_data_convert.csv）
  - 场景二：异常值处理后（outputs/2_data_cleaned.csv）
  - 场景三：去噪处理后（outputs/3_data_denoise.csv）
  - 场景四：特征选择后（outputs/4a_data_feat_selectedLstm.csv）

实现思路：
  - 对每个 CSV：检测主标签列（优先 'Machine failure' / 'machine_failure' / 'label'）
  - 若无时间列则生成一列 `time_stamp = range(n)`（仅作为按时间顺序划分的参考，不参与训练）
  - 按时间顺序 70%/15%/15% 划分 train/val/test（控制变量，保持一致）
  - 训练一个轻量的二分类模型（优先 XGBoost，失败则回退 GradientBoosting）
  - 使用验证集概率计算 AUC；F1 采用默认阈值 0.5（也可切换为按验证集自适应阈值）
  - 打印每个场景的 (val AUC, val F1)，并给出总表

用法示例：
  python 17_quick_timestamp_eval.py  --scenarios all
  python 17_quick_timestamp_eval.py  --scenarios s1,s3
  python 17_quick_timestamp_eval.py  --auto_best_thr  # F1 使用验证集自适应阈值
"""
import os
import argparse
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    from sklearn.ensemble import GradientBoostingClassifier as _GBDT
    _HAS_XGB = False

from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score, confusion_matrix


def _detect_label_col(df: pd.DataFrame) -> str:
    """优先使用新标签名，其次兼容历史别名；兜底为最后一列。"""
    if 'Machine failure' in df.columns:
        return 'Machine failure'
    if 'machine_failure' in df.columns:
        return 'machine_failure'
    if 'label' in df.columns:
        return 'label'
    return df.columns[-1]


def _detect_time_col(df: pd.DataFrame) -> str | None:
    for cand in ['time_stamp', 'Time stamp', 'timestamp', 'Timestamp']:
        if cand in df.columns:
            return cand
    return None


def _chronological_split(df: pd.DataFrame, time_col: str, ratios=(0.7, 0.15, 0.15)) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    n = len(df_sorted)
    i1 = int(ratios[0] * n)
    i2 = int((ratios[0] + ratios[1]) * n)
    return df_sorted.iloc[:i1], df_sorted.iloc[i1:i2], df_sorted.iloc[i2:]


def _prepare_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    label_col = _detect_label_col(df)
    # 仅保留数值型特征，排除标签与显式时间列
    time_col = _detect_time_col(df)
    exclude = {label_col}
    if time_col:
        exclude.add(time_col)
    feat_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feat_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)
    return X, y


def _train_eval(X_train, y_train, X_val, y_val, auto_best_thr=False) -> Dict[str, float]:
    if _HAS_XGB:
        clf = XGBClassifier(
            objective='binary:logistic',
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=42,
            eval_metric='auc'
        )
    else:
        clf = _GBDT(random_state=42)
    t0 = time.time(); clf.fit(X_train, y_train); train_sec = time.time() - t0

    # 概率预测
    if hasattr(clf, 'predict_proba'):
        val_prob = clf.predict_proba(X_val)[:, 1]
    else:
        val_prob = clf.decision_function(X_val)

    # AUC 按概率；F1 使用固定 0.5 或自适应阈值
    auc = float(roc_auc_score(y_val, val_prob))
    if auto_best_thr:
        best_f1, best_thr = 0.0, 0.5
        for thr in np.linspace(0.05, 0.95, 19):
            f1 = f1_score(y_val, (val_prob > thr).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        f1 = float(best_f1); thr = float(best_thr)
    else:
        thr = 0.5
        f1 = float(f1_score(y_val, (val_prob > thr).astype(int), zero_division=0))

    return dict(AUC=auc, F1=f1, thr=thr, train_time_s=float(train_sec))


def run_scenario(name: str, csv_path: str, auto_best_thr: bool=False) -> Dict[str, float]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"场景 {name} 输入文件不存在: {csv_path}")
    df = pd.read_csv(csv_path)
    label_col = _detect_label_col(df)
    time_col = _detect_time_col(df)
    if time_col is None:
        # 控制变量：统一生成时间戳列，仅用于顺序划分；不参与训练
        df['time_stamp'] = np.arange(len(df))
        time_col = 'time_stamp'

    # 时间顺序划分
    train_df, val_df, _ = _chronological_split(df, time_col, ratios=(0.7, 0.15, 0.15))

    # 数据准备
    X_train, y_train = _prepare_data(train_df)
    X_val, y_val     = _prepare_data(val_df)

    # 训练与验证
    metrics = _train_eval(X_train, y_train, X_val, y_val, auto_best_thr=auto_best_thr)
    print(f"场景[{name}]  Val AUC={metrics['AUC']:.3f}  F1={metrics['F1']:.3f}  (thr={metrics['thr']:.2f}, train {metrics['train_time_s']:.1f}s)")
    return metrics


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', type=str, default='all', help='要评估的场景列表：all 或逗号分隔 s1,s2,s3,s4')
    ap.add_argument('--auto_best_thr', action='store_true', help='F1 按验证集自适应阈值而非 0.5')
    ap.add_argument('--base_dir', type=str, default='outputs', help='CSV 所在目录（默认 outputs）')
    return ap.parse_args()


def main():
    args = parse_args()
    base = args.base_dir
    scenario_map = {
        's1': os.path.join(base, '1_data_convert.csv'),
        's2': os.path.join(base, '2_data_cleaned.csv'),
        's3': os.path.join(base, '3_data_denoise.csv'),
        's4': os.path.join(base, '4a_data_feat_selectedLstm.csv'),
    }

    if args.scenarios.strip().lower() == 'all':
        todo = ['s1', 's2', 's3', 's4']
    else:
        todo = [s.strip() for s in args.scenarios.split(',') if s.strip() in scenario_map]
        if not todo:
            raise ValueError('--scenarios 取值非法，应为 all 或 逗号分隔于 {s1,s2,s3,s4}')

    results = {}
    for key in todo:
        name = {
            's1': '场景一：数据识别后',
            's2': '场景二：异常值处理后',
            's3': '场景三：去噪处理后',
            's4': '场景四：特征选择后',
        }[key]
        metrics = run_scenario(name, scenario_map[key], auto_best_thr=args.auto_best_thr)
        results[key] = metrics

    # 汇总打印
    print('\n=== 验证结果汇总 ===')
    for k in todo:
        name = {
            's1': '场景一',
            's2': '场景二',
            's3': '场景三',
            's4': '场景四',
        }[k]
        m = results[k]
        print(f"{name}\tAUC={m['AUC']:.3f}\tF1={m['F1']:.3f}\tthr={m['thr']:.2f}")


if __name__ == '__main__':
    main()