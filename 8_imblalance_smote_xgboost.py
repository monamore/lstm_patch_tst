#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5_imblalance_smote_xgboost.py
---------------------------------
使用 SMOTE + 加权交叉熵（XGBoost 的 scale_pos_weight）
组合策略解决类别不平衡问题并进行机器故障二分类。

步骤：
1. 读取包含 machine_failure 标签的 CSV
2. 特征/标签划分，训练/测试集分割（保持比例）
3. 对训练集使用 SMOTE 进行过采样
4. 使用 XGBoostClassifier 训练，自动计算 scale_pos_weight
5. 评估指标：Accuracy、F1、ROC AUC 并保存模型
"""
#python 8_imblalance_smote_xgboost.py --input .\outputs\trainComb.csv   
import os, argparse, joblib, warnings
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


def load_data(csv_path: str):
    df = pd.read_csv(csv_path)
    if 'machine_failure' not in df.columns:
        raise ValueError('CSV 缺少 machine_failure 标签列')
    y = df['machine_failure'].astype(int).values
    X = df.drop(columns=['machine_failure']).values.astype(np.float32)
    return X, y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='outputs/trainComb.csv', help='输入 CSV')
    parser.add_argument('--test_size', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--random_state', type=int, default=42)
    parser.add_argument('--n_estimators', type=int, default=300)
    parser.add_argument('--max_depth', type=int, default=6)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--scale_pos_weight', type=float, default=0.1, help='手动设置正样本权重, 默认自动计算')
    parser.add_argument('--output_model', type=str, default='outputs/8_xgb_smote.pkl')
    args = parser.parse_args()

    os.makedirs('outputs', exist_ok=True)

    # 加载数据
    df = pd.read_csv(args.input)
    if 'machine_failure' not in df.columns:
        raise ValueError('输入 CSV 缺少 machine_failure 标签列')
    y = df['machine_failure'].astype(int).values
    X = df.drop(columns=['machine_failure']).values.astype(np.float32)

    # 训练/测试划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state)

    # 归一化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # SMOTE 过采样
    smote = SMOTE(random_state=args.random_state)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    # 计算正负样本权重（可被用户覆盖）
    if args.scale_pos_weight is not None:
        scale_pos_weight = args.scale_pos_weight
    else:
        pos = (y_train_sm == 1).sum()
        neg = (y_train_sm == 0).sum()
        scale_pos_weight = neg / pos if pos else 1.0
    print(f'scale_pos_weight = {scale_pos_weight:.3f}')

    # 保存过采样后的训练集
    train_comb2_path = os.path.join('outputs', 'trainCombXgboost.csv')
    pd.DataFrame(np.hstack([X_train_sm, y_train_sm.reshape(-1,1)]),
                 columns=[*df.drop(columns=['machine_failure']).columns, 'machine_failure']).to_csv(train_comb2_path, index=False)
    print(f'过采样后的训练集已保存至 {train_comb2_path}')

    # XGBoost 模型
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
    )
    model.fit(X_train_sm, y_train_sm)

    # 评估
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob > 0.5).astype(int)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)

    print('测试集评估:')
    print(f'Accuracy : {acc:.4f}')
    print(f'F1 Score : {f1:.4f}')
    print(f'ROC AUC  : {auc:.4f}')
    print('分类报告:\n', classification_report(y_test, pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f'TN:{tn}  FP:{fp}  FN:{fn}  TP:{tp}')

    # ROC 曲线
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC={auc:.3f}', color='orange')
    plt.plot([0,1],[0,1],'--', color='grey')
    plt.legend(); plt.title('SMOTE+XGB ROC')
    roc_path = os.path.join('outputs', 'roc_smote_xgb.png')
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f'ROC 图已保存至 {roc_path}')

    # 保存模型 & scaler
    joblib.dump({'model': model, 'scaler': scaler}, args.output_model)
    print(f'模型已保存为 {args.output_model}')

if __name__ == '__main__':
    main()