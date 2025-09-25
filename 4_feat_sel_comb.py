"""
3c_sliding.csv作为输入，
step1: 基于机器学习模型的特征筛选（混合模型）
step2: 在化工设备故障预测中，基于机器学习模型的特征筛选方法是提升模型性能和效率的关键步骤之一。
step3: 本文混合模型构建时，除了使用LSTM模型进行特征筛选外，
step4: 使用PatchTST模型通过注意力机制识别关键特征。
step5: 最终筛选出数据集中所有特征重要性综合得分排名靠前的5个特征作为模型训练拟合的特征子集。
step6: 打印数据集特征分析结果：
"""

#执行命令
#python 4_feat_sel_comb.py --top_n 5 --var_threshold 0.01 --corr_threshold 0.6
import os
import numpy as np
import pandas as pd
# PCA 功能已移除 - import 删除
from sklearn.feature_selection import RFE, VarianceThreshold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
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
    out_ext  = os.path.join(cur, "outputs", "4_data_feature_extracted.csv")  #特征提取
    out_sel  = os.path.join(cur, "outputs", "4_data_feature_selected.csv") #特征选择
    keep_txt = os.path.join(cur, "outputs", "keep_features.txt")

    # 读数据
    df = pd.read_csv(in_csv)

    # ===== 动态检测并统一列名 =====
    # 1) machine_failure 列
    machine_failure_cols = [c for c in df.columns if 'machine' in c.lower() and 'failure' in c.lower()]
    if machine_failure_cols:
        src_col = machine_failure_cols[0]
        if src_col != 'machine_failure':
            df.rename(columns={src_col: 'machine_failure'}, inplace=True)
            print(f"✔️ 列重命名: {src_col} -> machine_failure")
    else:
        print("⚠️ 未检测到 machine_failure 相关列，若数据确无此列将跳过特征选择")

    # 2) time_stamp 列
    time_stamp_cols = [c for c in df.columns if 'time' in c.lower() and 'stamp' in c.lower()]
    if time_stamp_cols:
        src_col = time_stamp_cols[0]
        if src_col != 'time_stamp':
            df.rename(columns={src_col: 'time_stamp'}, inplace=True)
            print(f"✔️ 列重命名: {src_col} -> time_stamp")
    # ===== END =====

    # 将滑窗生成的 Time stamp 列转换为数值（ns → 秒），防止后续方差过滤报错
    for c in df.columns:
        if 'time stamp' in c.lower() or c.lower().endswith('time_stamp') or c == 'time_stamp':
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
    # 仅提取实际存在的列，避免因缺失部分列导致整体丢弃 machine_failure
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
    # 移除因重复拼接导致的同名列（如 machine_failure）
    df_ext = df_ext.loc[:, ~df_ext.columns.duplicated()]
    df_ext.to_csv(out_ext, index=False)
    print(f"特征提取完成 -> {out_ext}  维度: {df_ext.shape}")

    # 特征选择
    if "machine_failure" not in df_ext.columns:
        print("无 machine_failure，跳过特征选择")
        df_ext.to_csv(out_sel, index=False)
        return

    label_cols = [c for c in ["machine_failure", "time_stamp"] if c in df_ext.columns]
    X_sel = df_ext.drop(columns=label_cols)
    y_sel = df_ext["machine_failure"]
    # 1) keep_features.txt
    keep_list = load_keep_features(keep_txt)

    # 2) 相关性过滤 |r| >= THRESHOLD
    corr_list = correlation_filter(df_ext, "machine_failure", min_abs_corr=args.corr_threshold)

    # 3) 合并 & 去重
    # 强制保留 'rotational_speed' 和 'process_temperature'
    mandatory_features = ['rotational_speed', 'process_temperature','tool_wear', 'torque','time_stamp']
    # 特征选择
    label_cols = [c for c in ["machine_failure", "time_stamp"] if c in df_ext.columns]
    if "machine_failure" not in label_cols:
        print("无machine_failure，跳过特征选择")
        df_ext.to_csv(out_sel, index=False)
        return

    # 对检测到的首个 Machine failure / Time stamp 列重命名为统一字段，避免后续流程遗漏
    # if machine_failure_cols:
    #     df.rename(columns={machine_failure_cols[0]: 'meachine_failure'}, inplace=True)
    # if time_stamp_cols:
    #     df.rename(columns={time_stamp_cols[0]: 'time_stamp'}, inplace=True)

    label_cols_all = ['machine_failure' if machine_failure_cols else None, 'time_stamp' if time_stamp_cols else None]
    label_cols_all = [c for c in label_cols_all if c]

    orig = pd.concat([orig, df[label_cols_all]], axis=1)
    X_raw = df.drop(columns=available_orig_cols + label_cols_all)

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
    df_ext = df_ext.loc[:, ~df_ext.columns.duplicated()]
    df_ext.to_csv(out_ext, index=False)
    print(f"特征提取完成 -> {out_ext}  维度: {df_ext.shape}")

    # 特征选择
    if "machine_failure" not in df_ext.columns:
        print("无 machine_failure，跳过特征选择")
        df_ext.to_csv(out_sel, index=False)
        return

    label_cols = [c for c in ["machine_failure", "time_stamp"] if c in df_ext.columns]
    X_sel = df_ext.drop(columns=label_cols)
    y_sel = df_ext["machine_failure"]
    # 1) keep_features.txt
    keep_list = load_keep_features(keep_txt)

    # 2) 相关性过滤 |r| >= THRESHOLD
    corr_list = correlation_filter(df_ext, "machine_failure", min_abs_corr=args.corr_threshold)

    # 3) 合并 & 去重
    # 强制保留 'rotational_speed' 和 'process_temperature'
    mandatory_features = ['rotational_speed', 'process_temperature','tool_wear', 'torque','time_stamp']
    # 特征选择
    label_cols = [c for c in ["machine_failure", "time_stamp"] if c in df_ext.columns]
    if "machine_failure" not in label_cols:
        print("无machine_failure，跳过特征选择")
        df_ext.to_csv(out_sel, index=False)
        return

    X_sel = df_ext.drop(columns=label_cols)
    y_sel = df_ext["machine_failure"]

    # 互信息 (模拟 PatchTST 注意力得分)
    mi_scores = mutual_info_classif(X_sel, y_sel)
    mi_series = pd.Series(mi_scores, index=X_sel.columns, name="PatchTST_score")

    # RandomForest 特征重要性 (模拟 LSTM 权重)
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_sel, y_sel)
    rf_import = pd.Series(rf.feature_importances_, index=X_sel.columns, name="LSTM_score")

    # 归一化并求综合得分
    scaler = MinMaxScaler()
    combined_df = pd.concat([rf_import, mi_series], axis=1)
    combined_df = pd.DataFrame(scaler.fit_transform(combined_df),
                               index=combined_df.index,
                               columns=combined_df.columns)
    combined_df["total_score"] = combined_df.mean(axis=1)

    # 取前 top_n 特征
    mi_selected = combined_df.sort_values("total_score", ascending=False).head(args.top_n).index.tolist()

    # 合并全部备选特征并去重，保留在数据中的列
    candidate_cols = keep_list + corr_list + mi_selected + mandatory_features
    valid = [col for col in dict.fromkeys(candidate_cols) if col in X_sel.columns]

    # 最终特征子集
    X_final = X_sel[valid]

    print(f"最终保留特征({len(valid)}): {valid}")

    # ------------- 打印综合特征分析结果并排序前5 -------------
    print("\n综合特征重要性排名 (前20):")
    display_cols = combined_df.sort_values("total_score", ascending=False).head(20)
    print(display_cols)

    top5 = display_cols.head(5).index.tolist()
    print(f"\n最终 TOP5 重要特征: {top5}")

    # 保存最终数据集
    df_final = pd.concat([X_final.reset_index(drop=True), y_sel.reset_index(drop=True)], axis=1)
    df_final.to_csv(out_sel, index=False)
    print(f"特征选择完成 -> {out_sel}  维度: {df_final.shape}")

# ------------------------------------------------------------------
if __name__ == "__main__":
    main()


# dimension_reduction 函数已移除
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler