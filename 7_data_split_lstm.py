import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
import time
from typing import List, Tuple
from sklearn.metrics import roc_auc_score
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as _GBDT
    _HAS_XGB = False
from sklearn.model_selection import StratifiedShuffleSplit
import numpy as np

# ---- 标签/时间列自动识别 ----

def _detect_label_col(df: pd.DataFrame) -> str:
    """优先使用新标签名，其次兼容历史别名。"""
    if 'Machine failure' in df.columns:
        return 'Machine failure'
    if 'machine_failure' in df.columns:
        return 'machine_failure'
    if 'label' in df.columns:
        return 'label'
    return df.columns[-1]


def _detect_time_col(df, prefer=None):
    """优先使用参数指定的时间列；否则自动探测常见列名。"""
    if prefer and prefer in df.columns:
        return prefer
    if 'Time stamp' in df.columns:
        return 'Time stamp'
    if 'time_stamp' in df.columns:
        return 'time_stamp'
    return None


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"输入文件不存在: {path}")
    return pd.read_csv(path)


def chronological_split(df: pd.DataFrame, time_col: str, ratios=(0.7, 0.15, 0.15)):
    """按时间顺序划分数据集 (train/val/test)"""
    if time_col not in df.columns:
        print(f"未找到时间列 {time_col} ，改用随机划分。")
        return random_split(df, ratios=ratios)

    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(ratios[0] * n)
    val_end = int((ratios[0] + ratios[1]) * n)

    train_df = df_sorted.iloc[:train_end]
    val_df = df_sorted.iloc[train_end:val_end]
    test_df = df_sorted.iloc[val_end:]
    return train_df, val_df, test_df


def random_split(df: pd.DataFrame, ratios=(0.7, 0.15, 0.15), random_state: int = 42):
    """随机划分数据集 (train/val/test)"""
    train_ratio, val_ratio, test_ratio = ratios

    train_df, temp_df = train_test_split(
        df,
        test_size=1 - train_ratio,
        random_state=random_state,
        shuffle=True,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=random_state,
        shuffle=True,
    )
    return train_df, val_df, test_df


def _print_shapes(df: pd.DataFrame, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, label_col: str | None = None):
    print(f"原始数据 shape: {df.shape}")
    print(f"训练集 shape: {train_df.shape}")
    print(f"验证集 shape: {val_df.shape}")
    print(f"测试集 shape: {test_df.shape}")
    if label_col and label_col in df.columns:
        feat_cols_train = [c for c in train_df.columns if c != label_col]
        feat_cols_val = [c for c in val_df.columns if c != label_col]
        feat_cols_test = [c for c in test_df.columns if c != label_col]
        print(f"训练集 X shape: ({len(train_df)}, {len(feat_cols_train)}), y shape: ({len(train_df)},)")
        print(f"验证集 X shape: ({len(val_df)}, {len(feat_cols_val)}), y shape: ({len(val_df)},)")
        print(f"测试集 X shape: ({len(test_df)}, {len(feat_cols_test)}), y shape: ({len(test_df)},)")


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    train_path = os.path.join(out_dir, "train_lstm.csv")
    val_path = os.path.join(out_dir, "val_lstm.csv")
    test_path = os.path.join(out_dir, "test_lstm.csv")


    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("数据集已拆分并保存：")
    print(f"  训练集: {train_path} shape={train_df.shape}")
    print(f"  验证集: {val_path} shape={val_df.shape}")
    print(f"  测试集: {test_path} shape={test_df.shape}")


def _detect_fault_cols(df: pd.DataFrame) -> list:
    return [c for c in ['TWF','HDF','PWF','OSF','RNF'] if c in df.columns]

# 组合标签：负样本=NEG；正样本=POS_{故障子类}[可选_G{间隔bin}]
# 若存在时间列且启用 gap bins，会按故障间隔的分位区间细分正样本标签，以保持“多久出现一次故障”的分布。

def _create_composite_labels(df: pd.DataFrame, label_col: str, fault_cols: list,
                             time_col: str | None = None, use_gap_bins: bool = False,
                             gap_bins: int = 3) -> pd.Series:
    labels = []
    df_work = df.copy()
    gap_bin_map = {}
    if use_gap_bins and time_col and time_col in df_work.columns:
        df_sorted = df_work.sort_values(time_col).reset_index()
        pos_idx = df_sorted.index[df_sorted[label_col] == 1].to_list()
        gaps = []
        last = None
        for i in pos_idx:
            if last is None:
                gaps.append(np.nan)
            else:
                gaps.append(i - last)
            last = i
        gaps_arr = np.array([g for g in gaps if not (isinstance(g, float) and np.isnan(g))])
        if len(gaps_arr) > 0:
            qs = np.quantile(gaps_arr, np.linspace(0, 1, gap_bins + 1))
            # 为每个正样本的原始行索引分配 gap bin
            gap_bins_assigned = []
            gi = 0
            for k, g in enumerate(gaps):
                if isinstance(g, float) and np.isnan(g):
                    gap_bins_assigned.append(0)
                else:
                    # 找到分位区间
                    b = int(np.clip(np.searchsorted(qs, g, side='right') - 1, 0, gap_bins - 1))
                    gap_bins_assigned.append(b)
            for k, ridx in enumerate(pos_idx):
                orig_idx = int(df_sorted.loc[ridx, 'index'])
                gap_bin_map[orig_idx] = int(gap_bins_assigned[k])
    # 组合标签生成
    for i, row in df_work.iterrows():
        if int(row[label_col]) == 1:
            # 选择第一个为1的故障子类，否则OTHER
            sub = 'OTHER'
            for c in fault_cols:
                try:
                    if int(row.get(c, 0)) == 1:
                        sub = c
                        break
                except Exception:
                    pass
            if use_gap_bins and i in gap_bin_map:
                labels.append(f"POS_{sub}_G{gap_bin_map[i]}")
            else:
                labels.append(f"POS_{sub}")
        else:
            labels.append('NEG')
    return pd.Series(labels, index=df_work.index, name='comp_label')

# 分层拆分：按复合标签保持正负与子类分布，并可近似保持故障出现频率模式

def stratified_split(df: pd.DataFrame, ratios=(0.7, 0.15, 0.15), label_col: str | None = None,
                     fault_cols: list | None = None, time_col: str | None = None,
                     use_gap_bins: bool = False, gap_bins: int = 3, random_state: int = 42):
    if label_col is None:
        label_col = _detect_label_col(df)
    if fault_cols is None:
        fault_cols = _detect_fault_cols(df)
    comp = _create_composite_labels(df, label_col, fault_cols, time_col, use_gap_bins, gap_bins)
    train_ratio, val_ratio, test_ratio = ratios
    # 第一段：train vs temp
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=1 - train_ratio, random_state=random_state)
    idx = np.arange(len(df))
    for tr_idx, temp_idx in sss1.split(idx, comp.values):
        train_df = df.iloc[tr_idx]
        temp_df = df.iloc[temp_idx]
        comp_temp = comp.iloc[temp_idx]
    # 第二段：val vs test（相对比例）
    rel_test = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=random_state)
    idx2 = np.arange(len(temp_df))
    for v_idx, te_idx in sss2.split(idx2, comp_temp.values):
        val_df = temp_df.iloc[v_idx]
        test_df = temp_df.iloc[te_idx]
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)

# 保证每个子集至少有若干正样本（machine failure=1），避免极端不均衡

def ensure_min_pos_each_split(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                              label_col: str, min_pos: int = 1, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    dfs = [train_df.copy(), val_df.copy(), test_df.copy()]
    pos_counts = [int((d[label_col] == 1).sum()) for d in dfs]
    need = [max(0, min_pos - c) for c in pos_counts]
    total_need = sum(need)
    if total_need == 0:
        return dfs[0], dfs[1], dfs[2]
    # 从拥有较多正样本的集合中转移正样本
    sources = sorted([(i, pos_counts[i]) for i in range(3)], key=lambda x: -x[1])
    pos_pool = []
    for i, _ in sources:
        pos_df = dfs[i][dfs[i][label_col] == 1]
        pos_pool.append((i, pos_df))
    for target_i in range(3):
        if need[target_i] <= 0:
            continue
        to_add = need[target_i]
        # 从源集合轮询提取
        for src_i, pos_df in pos_pool:
            if src_i == target_i:
                continue
            if len(pos_df) == 0:
                continue
            take_n = min(to_add, len(pos_df))
            take_rows = pos_df.sample(n=take_n, random_state=random_state)
            dfs[target_i] = pd.concat([dfs[target_i], take_rows]).drop_duplicates().reset_index(drop=True)
            dfs[src_i] = dfs[src_i].drop(take_rows.index, errors='ignore').reset_index(drop=True)
            to_add -= take_n
            # 更新源的正样本池
            pos_pool = [(si, dfs[si][dfs[si][label_col] == 1]) for si, _ in pos_pool]
            if to_add <= 0:
                break
    return dfs[0], dfs[1], dfs[2]

# 类别平衡：对每个子集按二分类进行欠采样或过采样（保持特征分布尽量不变）

def balance_binary(df: pd.DataFrame, label_col: str, method: str = 'none', random_state: int = 42) -> pd.DataFrame:
    if method == 'none':
        return df
    pos_df = df[df[label_col] == 1]
    neg_df = df[df[label_col] == 0]
    if len(pos_df) == 0 or len(neg_df) == 0:
        return df
    if method == 'undersample':
        n = min(len(pos_df), len(neg_df))
        pos_s = pos_df.sample(n=n, random_state=random_state)
        neg_s = neg_df.sample(n=n, random_state=random_state)
        return pd.concat([pos_s, neg_s]).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    elif method == 'oversample':
        n = max(len(pos_df), len(neg_df))
        # 简单过采样：重复采样少数类
        if len(pos_df) < len(neg_df):
            reps = int(np.ceil(n / len(pos_df)))
            pos_rep = pd.concat([pos_df] * reps).sample(n=n, random_state=random_state)
            return pd.concat([pos_rep, neg_df.sample(n=n, random_state=random_state)]).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
        else:
            reps = int(np.ceil(n / len(neg_df)))
            neg_rep = pd.concat([neg_df] * reps).sample(n=n, random_state=random_state)
            return pd.concat([pos_df.sample(n=n, random_state=random_state), neg_rep]).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    else:
        return df


def _evaluate_model(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                    label_col: str = None, seed: int = 42) -> Tuple[float, float, float]:
    """Train a quick gradient boosting model and return (val_auc, test_auc, train_sec)
    自动探测标签列（优先 'Machine failure'），兼容历史 'machine_failure'。"""
    if label_col is None or label_col not in train_df.columns:
        label_col = _detect_label_col(train_df)
    X_train = train_df.drop(columns=[label_col]).values
    y_train = train_df[label_col].values
    X_val = val_df.drop(columns=[label_col]).values
    y_val = val_df[label_col].values
    X_test = test_df.drop(columns=[label_col]).values
    y_test = test_df[label_col].values

    t0 = time.time()
    if _HAS_XGB:
        clf = XGBClassifier(
            objective='binary:logistic',
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=seed,
            eval_metric='auc'
        )
    else:
        clf = _GBDT(random_state=seed)
    clf.fit(X_train, y_train)
    train_sec = time.time() - t0

    # predict_proba if available else decision_function
    if hasattr(clf, 'predict_proba'):
        val_pred = clf.predict_proba(X_val)[:, 1]
        test_pred = clf.predict_proba(X_test)[:, 1]
    else:
        val_pred = clf.decision_function(X_val)
        test_pred = clf.decision_function(X_test)
    val_auc = roc_auc_score(y_val, val_pred)
    test_auc = roc_auc_score(y_test, test_pred)
    return val_auc, test_auc, train_sec


def sensitivity_analysis(df: pd.DataFrame, ratios_list: List[Tuple[float, float, float]],
                          use_chrono: bool, time_col: str, out_dir: str):
    rows = []
    for ratios in ratios_list:
        tr_ratio, val_ratio, te_ratio = ratios
        if use_chrono and time_col in df.columns:
            tr_df, val_df, te_df = chronological_split(df, time_col, ratios)
        else:
            tr_df, val_df, te_df = random_split(df, ratios)
        val_auc, test_auc, train_sec = _evaluate_model(tr_df, val_df, te_df)
        rows.append({
            'train_ratio': tr_ratio,
            'val_ratio': val_ratio,
            'test_ratio': te_ratio,
            'val_auc': round(val_auc, 6),
            'test_auc': round(test_auc, 6),
            'train_time_sec': round(train_sec, 3),
            'train_samples': len(tr_df),
            'val_samples': len(val_df),
            'test_samples': len(te_df)
        })
        print(f"比例 {ratios}: val_auc={val_auc:.4f}, test_auc={test_auc:.4f}, time={train_sec:.2f}s")
    df_out = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, 'split_ratio_compare.csv')
    df_out.to_csv(csv_path, index=False)
    print('分析结果已保存: ', csv_path)


def main():
    parser = argparse.ArgumentParser(description="数据集拆分脚本（支持分层与类别平衡）")
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join("outputs", "8_data_feat_sel2lstm.csv"),
        help="输入 CSV 文件路径，默认 outputs/8_data_feat_sel2lstm.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs2",
        help="输出目录，默认 outputs2",
    )
    parser.add_argument(
        "--time_col",
        type=str,
        default="time_stamp",
        help="按时间顺序或 gap bins 划分时的时间列名，默认 time_stamp",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="0.7,0.15,0.15",
        help="划分比例，如 '0.7,0.15,0.15'",
    )
    parser.add_argument(
        "--split_method",
        type=str,
        default="stratified",
        choices=["random","chrono","stratified","chrono_stratified"],
        help="划分方法：随机/时间/分层/时间+分层",
    )
    parser.add_argument(
        "--ensure_pos_each_split",
        action='store_true',
        help="确保每个子集至少包含正样本（Machine failure=1）",
    )
    parser.add_argument(
        "--min_pos_per_split",
        type=int,
        default=1,
        help="每个子集至少的正样本数",
    )
    parser.add_argument(
        "--balance",
        type=str,
        default="none",
        choices=["none","undersample","oversample"],
        help="对子集进行类别平衡的方法",
    )
    parser.add_argument(
        "--use_gap_bins",
        action='store_true',
        help="启用按故障间隔的分位区间细分（需时间列）",
    )
    parser.add_argument(
        "--gap_bins",
        type=int,
        default=3,
        help="故障间隔分位区间数量",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )
    # 保留原分析功能
    parser.add_argument(
        "--analyze",
        action='store_true',
        help="执行样本划分敏感性分析并生成对比表 split_ratio_compare.csv",
    )
    parser.add_argument(
        "--ratios_list",
        type=str,
        default="0.6,0.2,0.2;0.7,0.15,0.15;0.75,0.15,0.1",
        help="待评估的比例列表；仅用于敏感性分析",
    )
    args = parser.parse_args()

    cur_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = args.input if os.path.isabs(args.input) else os.path.join(cur_dir, args.input)
    output_dir = args.output if os.path.isabs(args.output) else os.path.join(cur_dir, args.output)

    df = load_data(input_path)
    label_col = _detect_label_col(df)
    fault_cols = _detect_fault_cols(df)
    time_col = _detect_time_col(df, prefer=args.time_col)

    # 解析比例
    try:
        parts = [float(x) for x in args.ratios.split(',')]
        assert len(parts) == 3 and np.isclose(sum(parts), 1.0)
        ratios = tuple(parts)
    except Exception:
        ratios = (0.7, 0.15, 0.15)
        print("ratios 参数非法，已回退为 0.7,0.15,0.15")

    # 根据方法拆分
    if args.split_method == 'chrono' and time_col:
        train_df, val_df, test_df = chronological_split(df, time_col, ratios)
    elif args.split_method == 'chrono_stratified' and time_col:
        # 时间顺序 + 分层：先按分层做比例划分，随后按原始时间排序，以避免明显时间泄露（近似策略）
        tr, va, te = stratified_split(df, ratios, label_col, fault_cols, time_col,
                                      use_gap_bins=args.use_gap_bins, gap_bins=args.gap_bins, random_state=args.seed)
        train_df = tr.sort_values(time_col).reset_index(drop=True)
        val_df = va.sort_values(time_col).reset_index(drop=True)
        test_df = te.sort_values(time_col).reset_index(drop=True)
    elif args.split_method == 'stratified':
        train_df, val_df, test_df = stratified_split(df, ratios, label_col, fault_cols, time_col,
                                                     use_gap_bins=args.use_gap_bins and bool(time_col),
                                                     gap_bins=args.gap_bins, random_state=args.seed)
    else:
        train_df, val_df, test_df = random_split(df, ratios)

    # 确保每个子集包含至少 min_pos 个正样本
    if args.ensure_pos_each_split:
        train_df, val_df, test_df = ensure_min_pos_each_split(train_df, val_df, test_df, label_col,
                                                              min_pos=args.min_pos_per_split, random_state=args.seed)

    # 类别平衡（可选）
    train_df = balance_binary(train_df, label_col, method=args.balance, random_state=args.seed)
    val_df = balance_binary(val_df, label_col, method=args.balance, random_state=args.seed)
    test_df = balance_binary(test_df, label_col, method=args.balance, random_state=args.seed)

    # 打印数据形状
    _print_shapes(df, train_df, val_df, test_df, label_col)
    save_splits(train_df, val_df, test_df, output_dir)

    # --- optional sensitivity analysis ---
    if args.analyze:
        ratios_strs = [r.strip() for r in args.ratios_list.split(';') if r.strip()]
        ratios_list = []
        for rs in ratios_strs:
            parts = [float(x) for x in rs.split(',')]
            if len(parts) != 3 or not np.isclose(sum(parts), 1.0):
                print(f"跳过非法比例配置: {rs}")
                continue
            ratios_list.append(tuple(parts))
        if len(ratios_list) == 0:
            print("未找到合法 ratios_list, 已跳过敏感性分析")
        else:
            use_chrono = args.time_col in df.columns
            sensitivity_analysis(df, ratios_list, use_chrono, args.time_col, output_dir)


if __name__ == "__main__":
    main()