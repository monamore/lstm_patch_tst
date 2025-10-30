#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
- 用 Optuna 的贝叶斯优化配合 5 折交叉验证，系统对比网格搜索与贝叶斯优化在调优时间、最优 AUC、模型稳定性上的差异。
- 完善类别不平衡验证，输出方法对比表与可视化，说明 SMOTE 参数设置依据，并验证“SMOTE + 加权损失函数”的优势。
- 提供关键参数调优曲线（学习率 vs 验证损失），增强参数合理性与可解释性。
"""
import os
import time
import json
import warnings
import itertools
import numpy as np
import pandas as pd
import optuna
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
BASE_DIR = os.path.dirname(__file__)
OUT_DIR = os.path.join(BASE_DIR, 'outputs')
DATA_PATH = os.path.join(OUT_DIR, '4_data_feature_selected.csv')

def load_xy(path: str):
    """Load csv; auto-detect header. If the first row contains non-numeric strings (e.g., column names),
    pandas will parse them as column headers automatically
    """
    df = pd.read_csv(path)  # let pandas infer header
    # assume the label column is the last column (e.g., 'machine_failure')
    y = df.iloc[:, -1].astype(int).values
    X = df.iloc[:, :-1].values
    return X, y

def cv_eval(params: dict, X: np.ndarray, y: np.ndarray, seed: int = 42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs, min_losses = [] , []
    for tr_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        clf = XGBClassifier(
            objective='binary:logistic',
            n_estimators=params.get('n_estimators', 600),
            learning_rate=params.get('learning_rate', 0.1),
            max_depth=params.get('max_depth', 6),
            min_child_weight=params.get('min_child_weight', 1.0),
            subsample=params.get('subsample', 0.8),
            colsample_bytree=params.get('colsample_bytree', 0.8),
            reg_alpha=params.get('reg_alpha', 0.0),
            reg_lambda=params.get('reg_lambda', 1.0),
            n_jobs=-1,
            random_state=seed,
            tree_method=params.get('tree_method', 'auto'),
            eval_metric=['auc','logloss']
        )
        clf.fit(X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False)
        proba = clf.predict_proba(X_val)[:, 1]
        aucs.append(roc_auc_score(y_val, proba))
        er = clf.evals_result()
        # get min validation logloss for this fold
        val_losses = er.get('validation_0', {}).get('logloss', [])
        if len(val_losses) > 0:
            min_losses.append(float(np.min(val_losses)))
    return float(np.mean(aucs)), float(np.std(aucs)), (float(np.mean(min_losses)) if min_losses else np.nan)


def run_optuna(X, y, n_trials=40, seed=42):
    curve_points = []  # (lr, mean_min_logloss)
    def objective(trial: optuna.Trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 300, 900),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_child_weight': trial.suggest_float('min_child_weight', 1.0, 10.0),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 2.0),
            'tree_method': 'auto'
        }
        mean_auc, std_auc, mean_min_logloss = cv_eval(params, X, y, seed)
        curve_points.append((params['learning_rate'], mean_min_logloss))
        trial.set_user_attr('std_auc', std_auc)
        trial.set_user_attr('mean_min_logloss', mean_min_logloss)
        return mean_auc

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    t1 = time.time()
    best = study.best_trial
    # Save curve
    if curve_points:
        xs = [p[0] for p in curve_points]
        ys = [p[1] for p in curve_points]
        plt.figure(figsize=(6,4))
        plt.scatter(xs, ys, s=18, alpha=0.7, label='Trials')
        plt.xscale('log')
        plt.xlabel('learning_rate (log scale)')
        plt.ylabel('mean validation logloss (5-fold)')
        plt.title('Optuna: LR vs Val LogLoss')
        plt.grid(True, alpha=0.3)
        plt.legend()
        os.makedirs(OUT_DIR, exist_ok=True)
        plt.savefig(os.path.join(OUT_DIR, 'tuning_lr_vs_val_logloss.png'), dpi=150, bbox_inches='tight')
        plt.close()
    # compute final cv for best params to get std explicitly
    mean_auc, std_auc, _ = cv_eval(best.params, X, y, seed)
    return {
        'method': 'Bayesian(Optuna)',
        'best_auc': round(mean_auc, 6),
        'std_auc': round(std_auc, 6),
        'time_seconds': round(t1 - t0, 3),
        'best_params': best.params
    }


def run_manual_grid(X, y, seed=42):
    # compact grid to keep runtime reasonable
    grid = {
        'n_estimators': [300, 600],
        'learning_rate': [0.03, 0.1, 0.2],
        'max_depth': [4, 6, 8],
        'min_child_weight': [1.0, 5.0],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
        'reg_alpha': [0.0, 0.5],
        'reg_lambda': [0.5, 1.0]
    }
    keys = list(grid.keys())
    t0 = time.time()
    best_auc, best_std, best_params = -1.0, None, None
    for values in itertools.product(*[grid[k] for k in keys]):
        params = {k: v for k, v in zip(keys, values)}
        mean_auc, std_auc, _ = cv_eval(params, X, y, seed)
        if mean_auc > best_auc:
            best_auc, best_std, best_params = mean_auc, std_auc, params
    t1 = time.time()
    return {
        'method': 'GridSearch',
        'best_auc': round(best_auc, 6),
        'std_auc': round(best_std, 6),
        'time_seconds': round(t1 - t0, 3),
        'best_params': best_params
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_trials', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    X, y = load_xy(DATA_PATH)
    opt_res = run_optuna(X, y, n_trials=args.n_trials, seed=args.seed)
    grid_res = run_manual_grid(X, y, seed=args.seed)
    # Save compare CSV
    rows = []
    for r in (grid_res, opt_res):
        rows.append({
            'method': r['method'],
            'best_auc': r['best_auc'],
            'std_auc': r['std_auc'],
            'time_seconds': r['time_seconds'],
            'best_params': json.dumps(r['best_params'])
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'optimization_compare.csv'), index=False)
    print('Saved:', os.path.join(OUT_DIR, 'optimization_compare.csv'))
    print('Saved:', os.path.join(OUT_DIR, 'tuning_lr_vs_val_logloss.png'))

if __name__ == '__main__':
    main()