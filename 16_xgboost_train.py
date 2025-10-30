#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
16_xgboost_train.py
使用树模型（XGBoost）进行机器故障二分类训练与评估（支持多目标）。

推荐输入：5b_sliding_window.py 生成的扁平化滑窗 CSV，例如：
- outputs/5b_slid_comb.csv 或 outputs/5b_slid_lstm.csv

脚本功能：
- 自动识别标签列（Machine failure/machine_failure/label 及 TWF/HDF/PWF/OSF/RNF）
- 排除时间列（严格限定为 timestamp/time_stamp/Time stamp），不排除 time_step*
- 仅保留数值型特征；缺失值按列中位数填充
- 时间序列切分（按顺序 70/15/15），不打乱
- 为每个目标训练 XGBoost 与早停，评估 AUC/ACC/F1/REC/PREC/FPR
- 按目标保存模型与特征重要性，并将所有目标评估结果汇总到 CSV

若环境中无 xgboost 库，将回退为 RandomForestClassifier（类权重平衡）。
"""

import os
import sys
import time
import json
import warnings
import argparse
import numpy as np
import pandas as pd
from typing import Tuple, List

warnings.filterwarnings("ignore")

# 优先使用 XGBoost；不可用时回退到 sklearn 的随机森林
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    from sklearn.ensemble import RandomForestClassifier
    XGB_AVAILABLE = False

from sklearn.metrics import (
    roc_auc_score, accuracy_score, recall_score,
    precision_score, confusion_matrix, f1_score,
    classification_report
)


def _is_time_col(name: str) -> bool:
    """严格识别真实时间列，避免误排除 time_step 特征"""
    s = str(name).strip().lower()
    # 明确允许 time_step*
    if 'time_step' in s:
        return False
    return s in { 'timestamp', 'time_stamp', 'time stamp' }


def _detect_label_cols(df: pd.DataFrame) -> List[str]:
    """识别多目标标签列：Machine failure/machine_failure/label 以及 TWF/HDF/PWF/OSF/RNF。若未命中，则兜底寻找仅含 0/1 的数值列。"""
    mapping = {str(c).strip().lower(): c for c in df.columns}
    cand = []
    # 主标签优先
    for key in ['machine failure', 'machine_failure', 'label']:
        if key in mapping:
            cand.append(mapping[key])
            break
    # 类型故障标签
    for key in ['twf', 'hdf', 'pwf', 'osf', 'rnf']:
        if key in mapping:
            cand.append(mapping[key])
    # 如果一个都没有，兜底：寻找仅包含 0/1 的数值列（可能已经是二分类标记）
    if not cand:
        for c in df.select_dtypes(include=[np.number]).columns:
            uniq = pd.unique(df[c].dropna())
            vals = pd.Series(uniq).astype(int).unique()
            if set(vals).issubset({0, 1}):
                cand.append(c)
    if not cand:
        raise ValueError("无法识别任何标签列（期望 Machine failure/machine_failure/label 或 TWF/HDF/PWF/OSF/RNF，或仅含 0/1 的数值列）。")
    # 去重并保持输入顺序
    seen = set()
    res = []
    for c in cand:
        if c not in seen:
            res.append(c)
            seen.add(c)
    return res


def _is_fault_type_col(name: str) -> bool:
    """检查是否为故障类型列，避免标签泄漏"""
    s = str(name).strip().upper()
    return s in ('TWF', 'HDF', 'PWF', 'OSF', 'RNF')

def _build_feature_cols(df: pd.DataFrame, label_cols: List[str]) -> List[str]:
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    feats = []
    label_set = set(label_cols)
    for c in num_cols:
        if c in label_set:
            continue
        if _is_time_col(c):
            continue
        if _is_fault_type_col(c):
            continue
        # 排除常见权重列
        if str(c).strip().lower() in ['sample_weight', 'weight']:
            continue
        feats.append(c)
    if not feats:
        raise ValueError("数值型特征列为空，请检查输入数据。")
    return feats


def load_dataframe_and_features(csv_path: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df = pd.read_csv(csv_path)
    # 若存在真实时间列（如 timestamp/Time stamp），按其排序
    time_cols = [c for c in df.columns if _is_time_col(c)]
    if time_cols:
        df = df.sort_values(time_cols[0]).reset_index(drop=True)
    label_cols = _detect_label_cols(df)
    feature_cols = _build_feature_cols(df, label_cols)
    # 缺失值填充（列中位数）
    df[feature_cols] = df[feature_cols].apply(lambda s: s.fillna(s.median()))
    return df, feature_cols, label_cols


def time_order_split(X: np.ndarray, y: np.ndarray, val_ratio=0.15, test_ratio=0.15):
    n = len(X)
    if n == 0:
        raise ValueError("样本数为 0，无法切分。")
    n_train = int(n * (1 - val_ratio - test_ratio))
    n_val   = int(n * (1 - test_ratio))
    X_train, y_train = X[:n_train], y[:n_train]
    X_val,   y_val   = X[n_train:n_val], y[n_train:n_val]
    X_test,  y_test  = X[n_val:], y[n_val:]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def evaluate_binary(probs: np.ndarray, labels: np.ndarray, thr: float = 0.5):
    auc = roc_auc_score(labels, probs)
    pred = (probs > thr).astype(int)
    prec = precision_score(labels, pred, zero_division=0)
    # 使用 labels=[0,1] 保证返回 2x2 矩阵，避免单类导致形状为 1x1
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(
        AUC=auc,
        ACC=accuracy_score(labels, pred),
        REC=recall_score(labels, pred),
        PREC=prec,
        FPR=fpr_val,
        F1=f1_score(labels, pred),
        prob=probs,
        label=labels,
    )


def train_xgb(X_train, y_train, X_val, y_val, args, sample_weight_train=None):
    pos = float(np.sum(y_train == 1))
    neg = float(len(y_train) - pos)
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    if XGB_AVAILABLE:
        model = XGBClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            reg_lambda=args.reg_lambda,
            reg_alpha=args.reg_alpha,
            random_state=args.random_state,
            tree_method='hist',
            eval_metric='auc',
            scale_pos_weight=scale_pos_weight,
            n_jobs=args.n_jobs,
        )
        fit_kwargs = dict(
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=False,
        )
        if sample_weight_train is not None:
            fit_kwargs['sample_weight'] = sample_weight_train
        # 兼容 xgboost 不同版本的早停参数：优先使用 early_stopping_rounds，失败则回退到 callbacks
        try:
            model.fit(X_train, y_train, early_stopping_rounds=args.early_stopping, **fit_kwargs)
        except TypeError:
            try:
                from xgboost.callback import EarlyStopping
                cbs = [EarlyStopping(rounds=args.early_stopping, save_best=True)]
                model.fit(X_train, y_train, callbacks=cbs, **fit_kwargs)
            except Exception:
                # 无早停回退
                model.fit(X_train, y_train, **fit_kwargs)
        return model, 'xgb'
    else:
        warnings.warn("未检测到 xgboost，回退到 RandomForestClassifier。")
        model = RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            class_weight='balanced_subsample',
            random_state=args.random_state,
            n_jobs=args.n_jobs,
        )
        model.fit(X_train, y_train)
        return model, 'rf'


def parse_args():
    p = argparse.ArgumentParser(description='XGBoost 树模型训练（使用 5b 扁平滑窗 CSV）')
    p.add_argument('--input', type=str, default='outputs/5b_slid_comb.csv', help='输入 CSV（建议用 5b_sliding_window 扁平化输出）')
    p.add_argument('--val_ratio', type=float, default=0.15, help='验证集比例')
    p.add_argument('--test_ratio', type=float, default=0.15, help='测试集比例')
    p.add_argument('--random_state', type=int, default=42)
    p.add_argument('--n_jobs', type=int, default=0)
    p.add_argument('--targets', type=str, default='auto', help='目标列：auto 或逗号分隔列名')
    # XGB 超参
    p.add_argument('--n_estimators', type=int, default=500)
    p.add_argument('--max_depth', type=int, default=6)
    p.add_argument('--learning_rate', type=float, default=0.05)
    p.add_argument('--subsample', type=float, default=0.8)
    p.add_argument('--colsample_bytree', type=float, default=0.8)
    p.add_argument('--reg_lambda', type=float, default=1.0)
    p.add_argument('--reg_alpha', type=float, default=0.0)
    p.add_argument('--early_stopping', type=int, default=50, help='早停轮数（xgboost 可用）')
    return p.parse_args()


def main():
    args = parse_args()
    ts = time.strftime('%Y%m%d_%H%M%S')
    os.makedirs('outputs', exist_ok=True)
    summary_csv = os.path.join('outputs', '16_xgb_multi_results.csv')

    print(f"📂 读取数据: {args.input}")
    df, feat_cols, auto_label_cols = load_dataframe_and_features(args.input)

    # 解析目标列参数
    if args.targets.strip().lower() == 'auto':
        targets = auto_label_cols
    else:
        # 用户指定列名列表，且必须存在于 df
        req = [s.strip() for s in args.targets.split(',') if s.strip()]
        targets = [c for c in req if c in df.columns]
        if not targets:
            raise ValueError("--targets 未匹配任何现有列，请检查输入。")

    # 可选的样本权重列
    sw_col = None
    for key in ['sample_weight', 'weight']:
        if key in {str(c).strip().lower(): c for c in df.columns}:
            sw_col = {str(c).strip().lower(): c for c in df.columns}[key]
            break

    print(f"🔎 目标列: {targets}")
    print(f"🧮 使用特征列数: {len(feat_cols)} -> {feat_cols[:6]}{'...' if len(feat_cols)>6 else ''}")

    # 缓存特征矩阵（避免重复构造）
    X_all = df[feat_cols].values.astype(np.float32)

    # 结果汇总头
    if not os.path.exists(summary_csv):
        pd.DataFrame([{
            'target': '', 'pos': 0, 'neg': 0,
            'thr': 0.5,
            'AUC': 0.0, 'ACC': 0.0, 'F1': 0.0, 'REC': 0.0, 'PREC': 0.0, 'FPR': 0.0,
            'train_time_s': 0.0,
            'model_kind': ''
        }]).head(0).to_csv(summary_csv, index=False)

    for target in targets:
        print(f"\n====== 🎯 训练目标: {target} ======")
        y_all = df[target].values.astype(np.float32)

        # 顺序切分
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = time_order_split(X_all, y_all, args.val_ratio, args.test_ratio)

        # 训练
        t0 = time.perf_counter()
        sw_train = None
        if sw_col is not None:
            sw_train = df.loc[:len(X_train)-1, sw_col].values.astype(np.float32)
        model, kind = train_xgb(X_train, y_train, X_val, y_val, args, sample_weight_train=sw_train)
        train_time = time.perf_counter() - t0

        # 评估（在验证集搜索最佳阈值）
        if XGB_AVAILABLE and kind == 'xgb':
            val_probs = model.predict_proba(X_val)[:, 1]
            test_probs = model.predict_proba(X_test)[:, 1]
        else:
            try:
                val_probs = model.predict_proba(X_val)[:, 1]
                test_probs = model.predict_proba(X_test)[:, 1]
            except Exception:
                val_raw = model.decision_function(X_val)
                test_raw = model.decision_function(X_test)
                def norm(sig):
                    s = (sig - sig.min()) / max(1e-8, (sig.max() - sig.min()))
                    return np.clip(s, 1e-6, 1-1e-6)
                val_probs = norm(val_raw)
                test_probs = norm(test_raw)

        # 搜索阈值（按 F1 最大）
        best_thr, best_f1 = 0.5, f1_score(y_val, (val_probs > 0.5).astype(int))
        for thr in np.linspace(0.1, 0.9, 81):
            f1 = f1_score(y_val, (val_probs > thr).astype(int))
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        print(f"🔎 验证集最佳阈值: {best_thr:.2f} (F1={best_f1:.3f})")

        metrics = evaluate_binary(test_probs, y_test, thr=best_thr)
        print("🧪 测试集评估指标:")
        print(f"Accuracy : {metrics['ACC']:.4f}")
        print(f"F1 Score : {metrics['F1']:.4f}")
        print(f"ROC AUC  : {metrics['AUC']:.4f}")
        print("分类报告:\n", classification_report(metrics['label'], (metrics['prob']>best_thr).astype(int), zero_division=0))
        print(f"训练耗时  : {train_time:.2f} s")

        # 保存模型（按目标命名）
        safe_tgt = str(target).replace(' ', '_').lower()
        if XGB_AVAILABLE and kind == 'xgb':
            model_path = os.path.join('outputs', f'16_xgb_model_{safe_tgt}.json')
            model.save_model(model_path)
            print(f"💾 模型已保存: {model_path}")
            # 特征重要性
            try:
                importances = model.feature_importances_
                fi_path = os.path.join('outputs', f'16_xgb_feature_importance_{safe_tgt}.csv')
                pd.DataFrame({'feature': feat_cols, 'importance': importances}).sort_values('importance', ascending=False).to_csv(fi_path, index=False)
                print(f"📈 特征重要性已保存: {fi_path}")
            except Exception:
                pass
        else:
            try:
                import joblib
                model_path = os.path.join('outputs', f'16_rf_model_{safe_tgt}.joblib')
                joblib.dump(model, model_path)
                print(f"💾 模型已保存: {model_path}")
            except Exception:
                pass

        # 写入结果文本（按目标命名），固定 labels=[0,1] 保证 2x2
        tn, fp, fn, tp = confusion_matrix(metrics['label'], (metrics['prob']>best_thr).astype(int), labels=[0, 1]).ravel()
        fpr_val = fp / (fp + tn) if (fp + tn) else 0.0
        metrics_path = os.path.join('outputs', f'16_xgb_metrics_{safe_tgt}_{ts}.txt')
        with open(metrics_path, 'w', encoding='utf-8') as fw:
            fw.write(f"Target   : {target}\n")
            fw.write(f"Command  : python {' '.join(sys.argv)}\n")
            fw.write(f"Timestamp: {time.strftime('%Y%m%d_%H%M%S')}\n\n")
            fw.write(f"Accuracy : {metrics['ACC']:.4f}\n")
            fw.write(f"F1 Score : {metrics['F1']:.4f}\n")
            fw.write(f"ROC AUC  : {metrics['AUC']:.4f}\n")
            fw.write(f"FPR      : {fpr_val:.4f}\n")
            fw.write(f"Threshold: {best_thr:.3f}\n")
            fw.write(f"Train Time: {train_time:.2f}s\n\n")
            fw.write("Classification Report:\n")
            fw.write(classification_report(metrics['label'], (metrics['prob']>best_thr).astype(int), zero_division=0))
        print(f"📝 结果已保存: {metrics_path}")

        # 结果汇总 CSV 追加
        pos = int(np.sum(y_train == 1))
        neg = int(np.sum(y_train == 0))
        row = {
            'target': target,
            'pos': pos,
            'neg': neg,
            'thr': float(best_thr),
            'AUC': float(metrics['AUC']),
            'ACC': float(metrics['ACC']),
            'F1': float(metrics['F1']),
            'REC': float(metrics['REC']),
            'PREC': float(metrics['PREC']),
            'FPR': float(metrics['FPR']),
            'train_time_s': float(train_time),
            'model_kind': kind,
        }
        pd.DataFrame([row]).to_csv(summary_csv, mode='a', header=False, index=False)
        print(f"📄 汇总结果追加: {summary_csv}")


if __name__ == '__main__':
    main()