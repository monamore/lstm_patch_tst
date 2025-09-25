"""
3_data_denoise.csv作为输入，
step1: 通过基于统计的方法进行初步筛选，使用方差阈值法移除方差较小的特征
step2: 根据特征和目标变量之间的相关系数，以此筛选出与目标变量相关性较高的特征
step3: 进入基于模型的特征重要性评估阶段，利用LSTM模型训练过程中评估的特征重要性，筛选出对模型性能贡献较大的特征
step4: 并结合随机森林或梯度提升机等模型进一步验证特征的重要性，确保筛选结果的可靠性
"""
import os
import numpy as np
import pandas as pd
# PCA 功能已移除 - import 删除
from sklearn.feature_selection import RFE, VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
import argparse
from sklearn.feature_selection import mutual_info_classif
# KernelPCA 功能已移除 - import 删除

#执行命令
#python 4_feature_selection_1.py --top_n 50 --dim_reduce --use_kernel_pca --pca_components 0.9

# ---------------- 工具 ----------------
def load_keep_features(path: str) -> list[str]:
    return [line.strip() for line in open(path)] if os.path.exists(path) else []

def hash_string_to_int(s: str) -> int:
    return hash(str(s)) % (10 ** 9)

# ---------------- PCA -----------------
# 已按照要求移除 PCA 功能，保留占位以避免引用错误
def perform_pca_extraction(*args, **kwargs):
    raise NotImplementedError("PCA 功能已移除")


# ---------------- 方差阈值过滤 ----------------
def variance_threshold_filter(X: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """移除方差低于阈值的特征
    参数
    ------
    X : 输入特征 DataFrame
    threshold : float, 方差阈值 (>=0)。默认 0 表示移除常数特征。
    返回
    ------
    过滤后的 DataFrame，仅包含方差高于阈值的特征。
    """
    if X.empty:
        print("空 DataFrame，跳过方差过滤")
        return X

    selector = VarianceThreshold(threshold=threshold)
    selector.fit(X)
    kept_columns = X.columns[selector.get_support()].tolist()
    removed_columns = [c for c in X.columns if c not in kept_columns]

    if removed_columns:
        print(f"方差阈值过滤 (阈值 = {threshold}) 移除 {len(removed_columns)} 个特征: {removed_columns}")
    else:
        print("方差阈值过滤未移除任何特征")

    return X[kept_columns]

# ---------------- 相关性过滤(|r|≥0.5) ----------------
def correlation_filter(df: pd.DataFrame, target: str,
                       min_abs_corr: float = 0.1) -> list[str]:
    if target not in df.columns:
        print(f"目标列 {target} 不存在，跳过相关性过滤")
        return []

    corr = df.corr(numeric_only=True)[target].sort_values(ascending=False)
    selected = corr[corr.abs() >= min_abs_corr].drop(target).index.tolist()

    # 打印正/负 Top 特征
    print("\n相关系数 Top 正向:")
    print(corr.head(10))
    print("\n相关系数 Top 负向:")
    print(corr.tail(10))

    print(f"\n满足 |r| ≥ {min_abs_corr} 的特征({len(selected)}): {selected}\n")
    return selected

# ---------------- RFE 兜底 ----------------
def rfe_fallback(X: pd.DataFrame, y: pd.Series, k: int = 5) -> pd.DataFrame:
    model = RandomForestClassifier(random_state=42)
    selector = RFE(model, n_features_to_select=k, step=1)
    selector.fit(X, y)
    cols = X.columns[selector.support_].tolist()
    print(f"RFE 兜底选择: {cols}")
    return X[cols]

# ---------------- 主流程 ----------------
def main():
    cur = os.path.dirname(os.path.abspath(__file__))
    in_csv   = os.path.join(cur, "outputs", "3c_sliding.csv")
    out_ext  = os.path.join(cur, "outputs", "4_data_feature_extractedLstm.csv")  #特征提取
    out_sel  = os.path.join(cur, "outputs", "4_data_feature_selectedLstm.csv") #特征选择
    keep_txt = os.path.join(cur, "outputs", "keep_featuresLstm.txt")

    # 读数据
    df = pd.read_csv(in_csv)
    # 动态识别并重命名 machine_failure / time_stamp 列，确保后续流程保留
    machine_failure_cols = [c for c in df.columns if 'machine failure' in c.lower() or 'machine_failure' in c.lower()]
    time_stamp_cols = [c for c in df.columns if 'time stamp' in c.lower() or 'time_stamp' in c.lower()]
    if machine_failure_cols:
        df.rename(columns={machine_failure_cols[0]: 'machine_failure'}, inplace=True)
    if time_stamp_cols:
        df.rename(columns={time_stamp_cols[0]: 'time_stamp'}, inplace=True)
    # 更新可用 label 列集合（后续如需使用）
    label_cols_detected = ['machine_failure' if machine_failure_cols else None, 'time_stamp' if time_stamp_cols else None]
    label_cols_detected = [c for c in label_cols_detected if c]
    # 将滑窗生成的 Time stamp 列转换为数值（ns → 秒），防止后续方差过滤报错
    for c in df.columns:
        if 'time stamp' in c.lower() or c.lower().endswith('time_stamp'):
            df[c] = pd.to_datetime(df[c], errors='coerce').view('int64') / 1e9  # 转成秒级浮点
    for col in ("product_id", "type"):
        if col in df.columns:
            df[col] = df[col].astype(str).apply(hash_string_to_int)

    # 分离原始列 / 待提取列
    orig_cols = [
        "product_id", "type", "air_temperature", "process_temperature",
        "rotational_speed", "torque", "tool_wear", "machine_failure",
        "twf", "hdf", "pwf", "osf", "rnf", "time_stamp"
    ]
    # 根据实际存在的列动态抽取，避免缺失列导致的 KeyError
    available_orig_cols = [c for c in orig_cols if c in df.columns]
    orig = df[available_orig_cols].copy()
    X_raw = df.drop(columns=available_orig_cols)
    # 将非数值列统一哈希映射为整数，便于后续数值处理
    for col in X_raw.select_dtypes(include=['object']).columns:
        X_raw[col] = X_raw[col].astype(str).apply(hash_string_to_int)
    y = orig[["machine_failure","time_stamp"]] if "machine_failure" in orig else pd.Series(np.zeros(len(df)))

    # PCA 提取
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_n', type=int, default=15, help='保留特征数')
    # PCA 相关参数已移除
    parser.add_argument('--var_threshold', type=float, default=0.0, help='方差阈值过滤阈值，默认 0 表示移除常数特征')
    parser.add_argument('--corr_threshold', type=float, default=0.6, help='相关性过滤阈值，默认 0.6')
    args = parser.parse_args()
    # 方差阈值过滤
    X_filtered = variance_threshold_filter(X_raw, threshold=args.var_threshold)

    # 直接使用方差过滤后的特征，无降维
    X_ext = X_filtered.copy()
    df_ext = pd.concat([orig.reset_index(drop=True), X_ext.reset_index(drop=True)], axis=1)
    df_ext.to_csv(out_ext, index=False)
    print(f"特征提取完成 -> {out_ext}  维度: {df_ext.shape}")

    # 特征选择
    label_cols = [c for c in ["machine_failure", "time_stamp"] if c in df_ext.columns]
    if "machine_failure" not in label_cols:
        print("无 machine_failure")
        df_ext.to_csv(out_sel, index=False)
        return

    X_sel = df_ext.drop(columns=label_cols)
    y_sel = df_ext[label_cols]
    # 1) keep_features.txt
    keep_list = load_keep_features(keep_txt)

    # 2) 相关性过滤 |r| >= THRESHOLD
    corr_list = correlation_filter(df_ext, "machine_failure", min_abs_corr=args.corr_threshold)

    # 3) 合并 & 去重
    # 强制保留 'rotational_speed' 和 'process_temperature'
    mandatory_features = ['rotational_speed', 'process_temperature','tool_wear', 'torque','time_stamp']

    # 互信息过滤
    mi_scores = mutual_info_classif(X_sel, y_sel['machine_failure'])
    mi_series = pd.Series(mi_scores, index=X_sel.columns)
    mi_selected = mi_series.nlargest(args.top_n).index.tolist()

    # 修改后的特征合并逻辑（替换原有combined_features部分）
    # 1) 优先保留通过相关性过滤的特征
    valid_features = [f for f in corr_list if f in X_sel.columns]
    
    # 2) 如果特征不足，用互信息结果补充
    if len(valid_features) < args.top_n:
        remaining = args.top_n - len(valid_features)
        mi_features = [f for f in mi_selected if f not in valid_features][:remaining]
        valid_features.extend(mi_features)
    
    # 3) 最后检查强制保留特征
    for f in mandatory_features:
        if f in X_sel.columns and f not in valid_features:
            valid_features.append(f)
    
    # 4) 严格去重
    valid_features = list(set(valid_features))
    combined_features = valid_features.copy()  # 兼容后续旧引用，避免 NameError
    # 5) 最终有效性检查
    valid = [f for f in valid_features if f in X_sel.columns]
    if len(valid) < len(valid_features):
        print(f"警告: {len(valid_features)-len(valid)}个特征不存在，已自动过滤")

    if len(valid) == 0:
        print("没有特征满足选择条件，保留所有原始特征。")
        X_final = X_sel
    else:
        X_final = X_sel[valid]
        if len(valid) < len(combined_features):
            print("无效特征已忽略:", set(combined_features) - set(valid))
        print(f"最终保留特征({len(valid)}): {valid}")

    df_final = pd.concat([X_final.reset_index(drop=True), y_sel.reset_index(drop=True)], axis=1)
    df_final.to_csv(out_sel, index=False)
    print(f"特征选择完成 -> {out_sel}  维度: {df_final.shape}")

# ------------------------------------------------------------------
if __name__ == "__main__":
    main()


# dimension_reduction 函数已移除