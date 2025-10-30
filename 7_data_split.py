"""
需分层或时间分层拆分，可使用：
- --split_method chrono|stratified|chrono_stratified
- --ensure_pos_each_split 保证每个子集至少一个阳性样本。

python 7_data_split.py --input outputs_with_fe/6_data_feat_sel2.csv --train_out outputs_with_fe/train_custom.csv --val_out outputs_with_fe/val_custom.csv --test_out outputs_with_fe/test_custom.csv --split_method stratified --ensure_pos_each_split

"""

import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
import time
from typing import List, Tuple
from sklearn.metrics import roc_auc_score
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as _GBDT
    _HAS_XGB = False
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

# ---- 高级分层拆分功能 ----

def _detect_fault_cols(df: pd.DataFrame) -> list[str]:
    """找出存在的故障子类型列（TWF/HDF/PWF/OSF/RNF）。"""
    candidates = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    return [c for c in candidates if c in df.columns]


def _create_composite_labels(df: pd.DataFrame, label_col: str, fault_cols: list[str],
                              use_gap_bins: bool = False, time_col: str | None = None,
                              gap_bins: int = 4) -> np.ndarray:
    """复合标签：NEG / POS_{fault} / POS_OTHER，并可附加时间分箱以近似保持时间分布。"""
    labels = []
    pos_mask = df[label_col].astype(int) == 1
    fault_arrs = {c: df[c].astype(int).values if c in df.columns else None for c in fault_cols}

    # 时间分箱（可选）
    if use_gap_bins and time_col and time_col in df.columns:
        # 使用秩统计做 qcut，鲁棒处理非数值时间戳
        ranks = df[time_col].rank(method='first')
        try:
            bins = pd.qcut(ranks, q=gap_bins, labels=False, duplicates='drop')
        except Exception:
            bins = pd.cut(ranks, bins=gap_bins, labels=False)
        bin_idx = bins.fillna(0).astype(int).values
    else:
        bin_idx = np.zeros(len(df), dtype=int)

    order = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    for i in range(len(df)):
        if not pos_mask.iloc[i]:
            tag = 'NEG'
        else:
            tag = 'POS_OTHER'
            for c in order:
                if c in fault_cols and fault_arrs[c] is not None and fault_arrs[c][i] == 1:
                    tag = f'POS_{c}'
                    break
        if use_gap_bins:
            tag = f'{tag}_G{bin_idx[i]}'
        labels.append(tag)
    return np.array(labels)


def stratified_split(df: pd.DataFrame, composite_labels: np.ndarray,
                     ratios=(0.7, 0.15, 0.15), seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """基于复合标签进行分层拆分，保证各子类在各子集中的占比接近。"""
    train_ratio, val_ratio, test_ratio = ratios
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(1 - train_ratio), random_state=seed)
    idx = np.arange(len(df))
    for train_idx, temp_idx in sss1.split(idx, composite_labels):
        pass
    temp_labels = composite_labels[temp_idx]
    rel_test = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    for val_idx_rel, test_idx_rel in sss2.split(temp_idx, temp_labels):
        val_idx = temp_idx[val_idx_rel]
        test_idx = temp_idx[test_idx_rel]
    return df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]


def _count_pos(df: pd.DataFrame, label_col: str) -> int:
    return int(df[label_col].astype(int).sum())


def _ensure_min_pos(df: pd.DataFrame, label_col: str, ratios, seed, composite_labels, min_pos=1, max_attempts=50):
    """尝试最多 max_attempts 次分层拆分，确保每个子集中至少 min_pos 个阳性样本。"""
    for attempt in range(max_attempts):
        tr, va, te = stratified_split(df, composite_labels, ratios=ratios, seed=seed + attempt)
        if all(_count_pos(x, label_col) >= min_pos for x in (tr, va, te)):
            return tr, va, te
    # 兜底：返回最后一次结果
    return tr, va, te


def _balance_train(train_df: pd.DataFrame, label_col: str, mode: str = 'none', seed: int = 42) -> pd.DataFrame:
    """对训练集进行二分类平衡（欠采样/过采样）。验证/测试不平衡以保真。"""
    if mode == 'none':
        return train_df
    pos_df = train_df[train_df[label_col] == 1]
    neg_df = train_df[train_df[label_col] == 0]
    np.random.seed(seed)
    if len(pos_df) == 0 or len(neg_df) == 0:
        return train_df
    if mode == 'undersample':
        if len(neg_df) > len(pos_df):
            neg_sample = neg_df.sample(n=len(pos_df), random_state=seed, replace=False)
            return pd.concat([pos_df, neg_sample]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        else:
            return train_df
    elif mode == 'oversample':
        if len(pos_df) < len(neg_df):
            pos_repl = pos_df.sample(n=len(neg_df) - len(pos_df), random_state=seed, replace=True)
            return pd.concat([neg_df, pos_df, pos_repl]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        else:
            return train_df
    else:
        return train_df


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


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                out_dir: str,
                train_out: str | None = None,
                val_out: str | None = None,
                test_out: str | None = None,
                base_dir: str | None = None):
    """保存拆分结果，支持命令行指定完整输出路径或仅文件名。

    若 train_out/val_out/test_out 提供的是文件名（不含目录），则写入到 out_dir；
    若提供的是完整路径（含目录或绝对路径），则按给定路径保存。
    """
    os.makedirs(out_dir, exist_ok=True)

    def _resolve_path(p: str | None, default_name: str) -> str:
        if p is None or str(p).strip() == "":
            return os.path.join(out_dir, default_name)
        # 如果包含目录部分，则认为是完整路径；否则拼接到 out_dir
        dname = os.path.dirname(p)
        if dname:
            # 若为绝对路径，直接使用；若为相对路径，基于 base_dir 解析
            if os.path.isabs(p):
                return p
            else:
                base = base_dir or os.getcwd()
                return os.path.join(base, p)
        else:
            return os.path.join(out_dir, p)

    train_path = _resolve_path(train_out, "train_comb.csv")
    val_path = _resolve_path(val_out, "val_comb.csv")
    test_path = _resolve_path(test_out, "test_comb.csv")

    # 确保目标目录存在
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    os.makedirs(os.path.dirname(val_path), exist_ok=True)
    os.makedirs(os.path.dirname(test_path), exist_ok=True)

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("数据集已拆分并保存：")
    print(f"  训练集: {train_path} shape={train_df.shape}")
    print(f"  验证集: {val_path} shape={val_df.shape}")
    print(f"  测试集: {test_path} shape={test_df.shape}")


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
    parser = argparse.ArgumentParser(description="数据集拆分脚本（支持随机/分层/时间/时间分层，含输入/输出参数）")
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join("outputs", "6_data_feat_sel2_fe.csv"),
        help="输入 CSV 文件路径，默认 outputs/6_data_feat_sel2_fe.csv（来自脚本6输出）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="输出目录，默认 outputs（可与 --train_out/--val_out/--test_out 组合使用）",
    )
    # 新增：允许命令行指定每个拆分文件的输出路径或文件名
    parser.add_argument("--train_out", type=str, default=None,
                        help="训练集输出文件名或完整路径，默认写入 --output/train_comb.csv")
    parser.add_argument("--val_out", type=str, default=None,
                        help="验证集输出文件名或完整路径，默认写入 --output/val_comb.csv")
    parser.add_argument("--test_out", type=str, default=None,
                        help="测试集输出文件名或完整路径，默认写入 --output/test_comb.csv")
    parser.add_argument(
        "--time_col",
        type=str,
        default="Time stamp",
        help="按时间顺序划分时的时间列名，默认 'Time stamp'",
    )
    parser.add_argument(
        "--analyze",
        action='store_true',
        help="执行样本划分敏感性分析并生成对比表 split_ratio_compare.csv",
    )
    parser.add_argument(
        "--ratios_list",
        type=str,
        default="0.6,0.2,0.2;0.7,0.15,0.15;0.75,0.15,0.1",
        help="待评估的比例列表，分号分隔，每个比例以逗号分隔，如 '0.7,0.15,0.15;0.6,0.2,0.2'",
    )
    # 新增：分层/时间分层、比率与平衡相关 CLI
    parser.add_argument("--split_method", choices=['random','chrono','stratified','chrono_stratified'], default='chrono',
                        help="划分方式：随机/时间顺序/分层/时间分层")
    parser.add_argument("--ratios", type=str, default="0.7,0.15,0.15", help="划分比例，格式 'train,val,test' 总和=1")
    parser.add_argument("--ensure_pos_each_split", action='store_true', help="确保每个子集至少有 1 个阳性")
    parser.add_argument("--min_pos_per_split", type=int, default=1, help="每个子集最少阳性样本数")
    parser.add_argument("--balance", choices=['none','undersample','oversample'], default='none', help="训练集类别平衡策略")
    parser.add_argument("--use_gap_bins", action='store_true', help="将时间列分箱纳入复合标签以近似保留时间分布")
    parser.add_argument("--gap_bins", type=int, default=4, help="时间分箱数量（与 --use_gap_bins 配合使用）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    cur_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = args.input if os.path.isabs(args.input) else os.path.join(cur_dir, args.input)
    output_dir = args.output if os.path.isabs(args.output) else os.path.join(cur_dir, args.output)

    df = load_data(input_path)
    label_col = _detect_label_col(df)
    fault_cols = _detect_fault_cols(df)

    # 解析比例
    try:
        ratios = tuple(float(x) for x in args.ratios.split(','))
        if len(ratios) != 3 or not np.isclose(sum(ratios), 1.0):
            raise ValueError
    except Exception:
        print("比例格式非法，回退使用 0.7,0.15,0.15")
        ratios = (0.7, 0.15, 0.15)

    # 自动检测时间列
    time_col = _detect_time_col(df, prefer=args.time_col)

    # 选择划分策略
    if args.split_method == 'random':
        train_df, val_df, test_df = random_split(df, ratios=ratios, random_state=args.seed)
    elif args.split_method == 'chrono':
        if time_col:
            train_df, val_df, test_df = chronological_split(df, time_col, ratios=ratios)
        else:
            print("未找到时间列，回退为随机划分。")
            train_df, val_df, test_df = random_split(df, ratios=ratios, random_state=args.seed)
    else:
        # 分层或时间分层
        use_gap = args.use_gap_bins or (args.split_method == 'chrono_stratified')
        comp_labels = _create_composite_labels(df, label_col, fault_cols, use_gap_bins=use_gap, time_col=time_col, gap_bins=args.gap_bins)
        if args.ensure_pos_each_split:
            train_df, val_df, test_df = _ensure_min_pos(df, label_col, ratios, args.seed, comp_labels, min_pos=args.min_pos_per_split)
        else:
            train_df, val_df, test_df = stratified_split(df, comp_labels, ratios=ratios, seed=args.seed)

    # 训练集类别平衡（只对训练集）
    train_df = _balance_train(train_df, label_col, mode=args.balance, seed=args.seed)

    # 打印数据形状
    _print_shapes(df, train_df, val_df, test_df, label_col)
    save_splits(train_df, val_df, test_df, output_dir,
                train_out=args.train_out, val_out=args.val_out, test_out=args.test_out,
                base_dir=cur_dir)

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