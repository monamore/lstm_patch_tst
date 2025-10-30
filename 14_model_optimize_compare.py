#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_model_optimize_compare.py

比较三种超参数调优方法（Grid Search、Bayesian Optimization、Genetic Algorithm）在相同数据集与模型上的效果。

运行示例：
python 14_model_optimize_compare.py --n_trials 25 --generations 10 --population 20

输出：
1. outputs/optimization_compare.csv : 每种方法的调优耗时、最佳 AUC、最佳 F1、最佳参数
2. 屏幕打印结果

依赖：optuna, xgboost, scikit-learn, pandas, numpy
GA 部分使用纯 numpy 实现，避免额外依赖。
"""

import argparse
import json
import os
import time
from typing import Dict, Any, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

# Optuna 可能未安装，运行前请确保安装： pip install optuna
try:
    import optuna
except ImportError:
    optuna = None
    print("Optuna 未安装，Bayesian Optimization 将被跳过！")

# ----------------- 数据加载 -----------------

def load_dataset(path: str = 'outputs/5_data_balanced.csv'):
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件 {path} 不存在，请先完成特征工程并生成该文件！")
    df = pd.read_csv(path)
    X = df.drop(columns=['machine_failure']).values.astype(np.float32)
    y = df['machine_failure'].values.astype(np.int64)
    return X, y

# ----------------- 评估辅助 -----------------

def cv_eval(params: Dict[str, Any], X: np.ndarray, y: np.ndarray, n_splits: int = 5):
    """交叉验证返回平均 AUC (primary) 与 F1 (secondary)"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs, f1s = [], []
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        model = XGBClassifier(**params, random_state=42, n_jobs=-1, eval_metric='logloss')
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        preds = (proba >= 0.5).astype(int)
        aucs.append(roc_auc_score(y_val, proba))
        f1s.append(f1_score(y_val, preds))
    return float(np.mean(aucs)), float(np.mean(f1s))

# ----------------- Grid Search -----------------

def run_grid_search(X, y):
    from itertools import product
    grid = {
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'n_estimators': [100, 300, 500],
        'subsample': [0.8, 1.0]
    }
    keys = list(grid.keys())
    results = []
    start = time.time()
    for values in product(*[grid[k] for k in keys]):
        params = dict(zip(keys, values))
        auc, f1 = cv_eval(params, X, y)
        results.append({**params, 'auc': auc, 'f1': f1})
    duration = time.time() - start
    best = max(results, key=lambda d: d['auc'])
    return duration, best

# ----------------- Bayesian Optimization (Optuna) -----------------

def run_optuna(X, y, n_trials=25):
    if optuna is None:
        return None, None

    def objective(trial):
        params = {
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'n_estimators': trial.suggest_int('n_estimators', 50, 600),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0)
        }
        auc, _ = cv_eval(params, X, y)
        return 1 - auc  # Optuna minimises

    study = optuna.create_study(direction='minimize')
    start = time.time()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    duration = time.time() - start
    best_params = study.best_params
    auc, f1 = cv_eval(best_params, X, y)
    return duration, {**best_params, 'auc': auc, 'f1': f1}

# ----------------- Genetic Algorithm -----------------

def random_param():
    """随机采样一个参数组合"""
    return {
        'learning_rate': 10 ** np.random.uniform(-2, -0.5),  # 0.01~0.3 log-uniform
        'max_depth': int(np.random.randint(3, 11)),
        'n_estimators': int(np.random.randint(50, 601)),
        'subsample': np.random.uniform(0.5, 1.0),
        'colsample_bytree': np.random.uniform(0.5, 1.0)
    }


def mutate(params: Dict[str, Any], pm: float = 0.2):
    for k in params.keys():
        if np.random.rand() < pm:
            params[k] = random_param()[k]
    return params


def crossover(p1: Dict[str, Any], p2: Dict[str, Any]):
    child = {}
    for k in p1.keys():
        child[k] = p1[k] if np.random.rand() < 0.5 else p2[k]
    return child


def run_genetic(X, y, generations=10, population_size=20, elite_frac=0.2, mutation_prob=0.2):
    pop: List[Dict[str, Any]] = [random_param() for _ in range(population_size)]
    start = time.time()
    for gen in range(generations):
        scores = [cv_eval(ind, X, y)[0] for ind in pop]
        elite_idx = np.argsort(scores)[-int(elite_frac * population_size):]  # 最优AUC靠后
        elites = [pop[i] for i in elite_idx]
        # 生成新种群
        new_pop = elites.copy()
        while len(new_pop) < population_size:
            p1, p2 = np.random.choice(elites, 2, replace=True)
            child = crossover(p1, p2)
            child = mutate(child, mutation_prob)
            new_pop.append(child)
        pop = new_pop
    # 完成后评估所有个体，取最佳
    final_scores = [(ind, cv_eval(ind, X, y)) for ind in pop]
    best_ind, (best_auc, best_f1) = max(final_scores, key=lambda x: x[1][0])
    duration = time.time() - start
    return duration, {**best_ind, 'auc': best_auc, 'f1': best_f1}

# ----------------- 主流程 -----------------

def main():
    parser = argparse.ArgumentParser(description='Compare Grid, Bayesian, GA optimization')
    parser.add_argument('--data', default='outputs/5_data_balanced.csv', help='CSV with features + machine_failure')
    parser.add_argument('--n_trials', type=int, default=25, help='Optuna trials')
    parser.add_argument('--generations', type=int, default=10, help='GA generations')
    parser.add_argument('--population', type=int, default=20, help='GA population size')
    args = parser.parse_args()

    X, y = load_dataset(args.data)

    methods = {}

    print('Running Grid Search ...')
    dur_grid, best_grid = run_grid_search(X, y)
    methods['GridSearch'] = {'time': dur_grid, **best_grid}

    print('Running Bayesian Optimization (Optuna) ...')
    if optuna is not None:
        dur_bayes, best_bayes = run_optuna(X, y, args.n_trials)
        methods['BayesOpt'] = {'time': dur_bayes, **best_bayes}
    else:
        methods['BayesOpt'] = {'time': None}

    print('Running Genetic Algorithm ...')
    dur_ga, best_ga = run_genetic(X, y, args.generations, args.population)
    methods['GeneticAlg'] = {'time': dur_ga, **best_ga}

    # 保存结果
    os.makedirs('outputs', exist_ok=True)
    out_csv = 'outputs/optimization_compare.csv'
    pd.DataFrame.from_dict(methods, orient='index').to_csv(out_csv)
    print(f'>>> Results saved to {out_csv}')

    # 打印整表
    print(pd.DataFrame.from_dict(methods, orient='index'))

    # 选最优方法 (按 AUC)
    best_method = max(methods.items(), key=lambda kv: kv[1].get('auc', 0))[0]
    print(f"\n[Recommended] Best tuning method is: {best_method}")

    # 可选：写出 json 配置供 10_lstm_training 引用
    best_params = methods[best_method]
    with open('outputs/best_xgb_params.json', 'w', encoding='utf-8') as fw:
        json.dump(best_params, fw, indent=2)
    print('Best params JSON saved -> outputs/best_xgb_params.json')

if __name__ == '__main__':
    main()