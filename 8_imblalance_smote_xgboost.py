#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
8_imblalance_smote_xgboost.py
---------------------------------
使用 SMOTE + 加权交叉熵（XGBoost 的 scale_pos_weight）
组合策略解决类别不平衡问题，并支持多目标二分类训练与评估。

功能：
- 自动识别标签列（Machine failure/machine_failure/label 及 TWF/HDF/PWF/OSF/RNF）
- 排除真实时间列（timestamp/time_stamp/Time stamp），保留 time_step*
- 仅保留数值型特征；缺失值按列中位数填充
- 训练/验证/测试切分（随机且可分层），在验证集上搜索最佳阈值（F1 最大）
- 对训练集使用 SMOTE 过采样，训练 XGBoost 并评估 AUC/ACC/F1/REC/PREC/FPR
- 按目标保存模型、ROC 与过采样训练集，汇总结果到 CSV
"""
#python 8_imblalance_smote_xgboost.py --input .\outputs\trainComb.csv   
import os, argparse, joblib, warnings, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix, roc_curve)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')


def _is_time_col(name: str) -> bool:
    s = str(name).strip().lower()
    if 'time_step' in s:
        return False
    return s in {'timestamp', 'time_stamp', 'time stamp'}


def _detect_label_cols(df: pd.DataFrame):
    mapping = {str(c).strip().lower(): c for c in df.columns}
    cand = []
    for key in ['machine failure', 'machine_failure', 'label']:
        if key in mapping:
            cand.append(mapping[key])
            break
    for key in ['twf', 'hdf', 'pwf', 'osf', 'rnf']:
        if key in mapping:
            cand.append(mapping[key])
    if not cand:
        for c in df.select_dtypes(include=[np.number]).columns:
            uniq = pd.unique(df[c].dropna())
            vals = pd.Series(uniq).astype(int).unique()
            if set(vals).issubset({0, 1}):
                cand.append(c)
    if not cand:
        raise ValueError('无法识别任何标签列。')
    seen = set(); res = []
    for c in cand:
        if c not in seen:
            res.append(c); seen.add(c)
    return res


def _build_feature_cols(df: pd.DataFrame, label_cols):
    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    feats = []
    label_set = set(label_cols)
    for c in num_cols:
        if c in label_set:
            continue
        if _is_time_col(c):
            continue
        if str(c).strip().lower() in ['sample_weight', 'weight']:
            continue
        feats.append(c)
    if not feats:
        raise ValueError('数值型特征列为空，请检查输入数据。')
    return feats


def evaluate_binary(probs: np.ndarray, labels: np.ndarray, thr: float = 0.5):
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float('nan')
    pred = (probs > thr).astype(int)
    prec = classification_report(labels, pred, output_dict=True, zero_division=0)['weighted avg']['precision']
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) else 0.0
    return dict(
        AUC=auc,
        ACC=accuracy_score(labels, pred),
        REC=f1_score(labels, pred, zero_division=0),
        PREC=prec,
        FPR=fpr_val,
        F1=f1_score(labels, pred, zero_division=0),
        prob=probs,
        label=labels,
    )


def _safe_stratify(y):
    # 当 y 唯一值不足两类时，不进行分层
    return y if len(np.unique(y)) > 1 else None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='outputs/trainComb.csv', help='输入 CSV')
    parser.add_argument('--targets', type=str, default='auto', help='目标列：auto 或逗号分隔列名')
    parser.add_argument('--test_size', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='验证集比例（在训练集中切分）')
    parser.add_argument('--random_state', type=int, default=42)
    parser.add_argument('--n_estimators', type=int, default=300)
    parser.add_argument('--max_depth', type=int, default=6)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--scale_pos_weight', type=str, default='auto', help='正样本权重：auto 或数值')
    args = parser.parse_args()

    os.makedirs('outputs', exist_ok=True)
    ts = time.strftime('%Y%m%d_%H%M%S')
    summary_csv = os.path.join('outputs', '8_xgb_multi_results.csv')
    if not os.path.exists(summary_csv):
        pd.DataFrame([{
            'target': '', 'pos': 0, 'neg': 0, 'thr': 0.5,
            'AUC': 0.0, 'ACC': 0.0, 'F1': 0.0, 'REC': 0.0, 'PREC': 0.0, 'FPR': 0.0,
            'train_time_s': 0.0,
        }]).head(0).to_csv(summary_csv, index=False)

    # 加载与预处理
    df = pd.read_csv(args.input)
    time_cols = [c for c in df.columns if _is_time_col(c)]
    if time_cols:
        df = df.sort_values(time_cols[0]).reset_index(drop=True)
    label_cols = _detect_label_cols(df)
    feat_cols = _build_feature_cols(df, label_cols)
    df[feat_cols] = df[feat_cols].apply(lambda s: s.fillna(s.median()))

    # 选择目标列表
    if args.targets.strip().lower() == 'auto':
        targets = label_cols
    else:
        req = [s.strip() for s in args.targets.split(',') if s.strip()]
        targets = [c for c in req if c in df.columns]
        if not targets:
            raise ValueError('--targets 未匹配任何现有列')

    print(f"📂 读取数据: {args.input}")
    print(f"🔎 目标列: {targets}")
    print(f"🧮 使用特征列数: {len(feat_cols)} -> {feat_cols[:6]}{'...' if len(feat_cols)>6 else ''}")

    X_all = df[feat_cols].values.astype(np.float32)

    for target in targets:
        print(f"\n====== 🎯 训练目标: {target} ======")
        y_all = df[target].values.astype(np.float32)

        # 初次随机分割（尽量分层）
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=args.test_size, stratify=_safe_stratify(y_all), random_state=args.random_state)

        # 再从训练集中划分验证集
        X_train_base, X_val, y_train_base, y_val = train_test_split(
            X_train, y_train, test_size=args.val_ratio, stratify=_safe_stratify(y_train), random_state=args.random_state)

        # 归一化（基于训练集）
        scaler = StandardScaler()
        X_train_base = scaler.fit_transform(X_train_base)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        # SMOTE 过采样（仅训练集）
        smote = SMOTE(random_state=args.random_state)
        X_train_sm, y_train_sm = smote.fit_resample(X_train_base, y_train_base)

        # 正负样本权重
        if args.scale_pos_weight.strip().lower() == 'auto':
            pos = (y_train_sm == 1).sum(); neg = (y_train_sm == 0).sum()
            scale_pos_weight = (neg / pos) if pos else 1.0
        else:
            try:
                scale_pos_weight = float(args.scale_pos_weight)
            except Exception:
                scale_pos_weight = 1.0
        print(f'scale_pos_weight = {scale_pos_weight:.3f}')

        # 模型训练
        t0 = time.perf_counter()
        model = XGBClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.lr,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='binary:logistic',
            eval_metric='auc',
            scale_pos_weight=scale_pos_weight,
            random_state=args.random_state,
            n_jobs=-1,
            tree_method='hist',
        )
        model.fit(X_train_sm, y_train_sm)
        train_time = time.perf_counter() - t0

        # 阈值搜索（验证集）
        val_prob = model.predict_proba(X_val)[:, 1]
        best_thr, best_f1 = 0.5, f1_score(y_val, (val_prob > 0.5).astype(int))
        for thr in np.linspace(0.1, 0.9, 81):
            f1 = f1_score(y_val, (val_prob > thr).astype(int))
            if f1 > best_f1:
                best_f1, best_thr = f1, thr
        print(f"🔎 验证集最佳阈值: {best_thr:.2f} (F1={best_f1:.3f})")

        # 测试集评估
        test_prob = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_binary(test_prob, y_test, thr=best_thr)
        print('🧪 测试集评估:')
        print(f"Accuracy : {metrics['ACC']:.4f}")
        print(f"F1 Score : {metrics['F1']:.4f}")
        print(f"ROC AUC  : {metrics['AUC']}")
        print('分类报告:\n', classification_report(y_test, (test_prob>best_thr).astype(int), zero_division=0))
        tn, fp, fn, tp = confusion_matrix(y_test, (test_prob>best_thr).astype(int), labels=[0,1]).ravel()
        print(f'TN:{tn}  FP:{fp}  FN:{fn}  TP:{tp}')

        # ROC 曲线（若 AUC 可用）
        try:
            fpr, tpr, _ = roc_curve(y_test, test_prob)
            plt.figure()
            label_txt = f'AUC={metrics["AUC"]:.3f}' if not np.isnan(metrics['AUC']) else 'AUC=N/A'
            plt.plot(fpr, tpr, label=label_txt, color='orange')
            plt.plot([0,1],[0,1],'--', color='grey')
            plt.legend(); plt.title(f'SMOTE+XGB ROC ({target})')
            roc_path = os.path.join('outputs', f'roc_smote_xgb_{str(target).replace(" ", "_").lower()}.png')
            plt.savefig(roc_path, dpi=300)
            plt.close()
            print(f'ROC 图已保存至 {roc_path}')
        except Exception:
            print('ROC 曲线绘制跳过（可能为单类测试集）。')

        # 保存模型 & scaler（按目标）
        out_model = os.path.join('outputs', f'8_xgb_smote_{str(target).replace(" ", "_").lower()}.pkl')
        joblib.dump({'model': model, 'scaler': scaler}, out_model)
        print(f'模型已保存为 {out_model}')

        # 保存过采样后的训练集（按目标）
        train_sm_path = os.path.join('outputs', f'8_train_smote_{str(target).replace(" ", "_").lower()}.csv')
        pd.DataFrame(np.hstack([X_train_sm, y_train_sm.reshape(-1,1)]),
                     columns=[*feat_cols, target]).to_csv(train_sm_path, index=False)
        print(f'过采样训练集已保存至 {train_sm_path}')

        # 结果汇总追加
        pos = int(np.sum(y_train_base == 1))
        neg = int(np.sum(y_train_base == 0))
        row = {
            'target': target,
            'pos': pos,
            'neg': neg,
            'thr': float(best_thr),
            'AUC': float(metrics['AUC']) if not np.isnan(metrics['AUC']) else np.nan,
            'ACC': float(metrics['ACC']),
            'F1': float(metrics['F1']),
            'REC': float(f1_score(y_test, (test_prob>best_thr).astype(int))),
            'PREC': float(classification_report(y_test, (test_prob>best_thr).astype(int), output_dict=True, zero_division=0)['weighted avg']['precision']),
            'FPR': float((fp / (fp + tn)) if (fp + tn) else 0.0),
            'train_time_s': float(train_time),
        }
        pd.DataFrame([row]).to_csv(summary_csv, mode='a', header=False, index=False)
        print(f"📄 汇总结果追加: {summary_csv}")

if __name__ == '__main__':
    main()