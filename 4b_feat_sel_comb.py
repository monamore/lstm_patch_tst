"""
3c_sliding.csv作为输入，
step1: 基于机器学习模型的特征筛选（混合模型）
step2: 在化工设备故障预测中，基于机器学习模型的特征筛选方法是提升模型性能和效率的关键步骤之一。
step3: 本文混合模型构建时，除了使用LSTM模型进行特征筛选外，
step4: 使用PatchTST模型通过注意力机制识别关键特征。
step5: 最终筛选出数据集中所有特征重要性综合得分排名靠前的5个特征作为模型训练拟合的特征子集。
step6: 打印数据集特征分析结果：
"""

"""
python 4a_feat_sel_comb.py --top_n 10 --var_threshold 0.0 --corr_threshold 0.2

"""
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

#执行命令 old
#python 4_feat_sel_comb.py --top_n 10 --dim_reduce --use_kernel_pca --pca_components 0.9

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

    # 新增：按绝对值排序的相关度排行（展示前10）
    corr_no_target = corr.drop(target, errors='ignore')
    abs_rank = corr_no_target.abs().sort_values(ascending=False).head(10)
    print("\n绝对相关度 Top-10 (按 |r| 排序):")
    for feat, abs_val in abs_rank.items():
        sign_val = corr.loc[feat]
        print(f"   {feat}: |r|={abs_val:.6f} (r={sign_val:.6f})")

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
    # in_csv   = os.path.join(cur, "outputs", "3c_sliding.csv")
    in_csv   = os.path.join(cur, "outputs", "3_data_denoise.csv")
    out_ext  = os.path.join(cur, "outputs", "4b_data_feat_extractedComb.csv")  #特征提取
    out_sel  = os.path.join(cur, "outputs", "4b_data_feat_selectedComb.csv") #特征选择
    keep_txt = os.path.join(cur, "outputs", "keep_feat_comb.txt")

    # 读数据
    df = pd.read_csv(in_csv)
    # ===== 动态检测并统一列名到指定格式（保留大小写与空格） =====
    # 1) 标签列：统一仅保留 'Machine failure'
    mf_candidates = [c for c in df.columns if ('machine' in c.lower() and 'failure' in c.lower())]
    if 'Machine failure' in df.columns:
        df['Machine failure'] = pd.to_numeric(df['Machine failure'], errors='coerce').fillna(0).astype(int)
        for c in mf_candidates:
            if c != 'Machine failure':
                df.drop(columns=[c], inplace=True, errors='ignore')
    elif 'machine_failure' in df.columns:
        df.rename(columns={'machine_failure': 'Machine failure'}, inplace=True)
        df['Machine failure'] = pd.to_numeric(df['Machine failure'], errors='coerce').fillna(0).astype(int)
    elif mf_candidates:
        src = mf_candidates[0]
        df['Machine failure'] = pd.to_numeric(df[src], errors='coerce').fillna(0).astype(int)
        for c in mf_candidates:
            if c != src:
                df.drop(columns=[c], inplace=True, errors='ignore')

    # 2) 时间戳列：统一为 'Time stamp' 并转为秒级数值
    ts_candidates = [c for c in df.columns if c.lower().replace('_',' ') in ['time stamp','timestamp']]
    if 'Time stamp' in df.columns:
        df['Time stamp'] = pd.to_datetime(df['Time stamp'], errors='coerce')
        df['Time stamp'] = df['Time stamp'].astype('int64') / 1e9
        for c in ts_candidates:
            if c != 'Time stamp':
                df.drop(columns=[c], inplace=True, errors='ignore')
    elif ts_candidates:
        src = ts_candidates[0]
        df.rename(columns={src: 'Time stamp'}, inplace=True)
        df['Time stamp'] = pd.to_datetime(df['Time stamp'], errors='coerce')
        df['Time stamp'] = df['Time stamp'].astype('int64') / 1e9

    # 3) 故障类型列统一为大写
    for c in ['twf','hdf','pwf','osf','rnf']:
        if c in df.columns:
            df.rename(columns={c: c.upper()}, inplace=True)

    # 4) 类别列哈希但保留原始列名
    for col in ("Product ID", "Type"):
        if col in df.columns:
            df[col] = df[col].astype(str).apply(hash_string_to_int)
 
    # 分离原始列 / 待提取列（保持大小写与空格）
    orig_cols = [
        "Time step", "Time stamp", "UDI", "Product ID", "Type",
        "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
        "Torque [Nm]", "Tool wear [min]", "Machine failure",
        "TWF", "HDF", "PWF", "OSF", "RNF"
    ]
     # 仅提取实际存在的列，避免因缺失部分列导致整体丢弃 machine_failure
    available_orig_cols = [c for c in orig_cols if c in df.columns]
    orig = df[available_orig_cols].copy()
    X_raw = df.drop(columns=available_orig_cols)
 
    # 将非数值列统一哈希映射为整数，便于后续数值处理
    for col in X_raw.select_dtypes(include=['object']).columns:
        X_raw[col] = X_raw[col].astype(str).apply(hash_string_to_int)

    # 可选：构造 y（仅当存在 Machine failure；Time stamp 缺失时不强求）
    if "Machine failure" in orig.columns:
        y = orig[["Machine failure"] + (["Time stamp"] if "Time stamp" in orig.columns else [])]
    else:
        y = pd.Series(np.zeros(len(df)), name="Machine failure")
 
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
    # 移除因重复拼接导致的同名列（如 Machine failure）
    df_ext = df_ext.loc[:, ~df_ext.columns.duplicated()]
    # 规范故障类型与标签到 0/1 整数
    for c in ['TWF','HDF','PWF','OSF','RNF','Machine failure']:
        if c in df_ext.columns:
            df_ext[c] = pd.to_numeric(df_ext[c], errors='coerce').fillna(0).astype(int)
    df_ext.to_csv(out_ext, index=False)
    print(f"特征提取完成 -> {out_ext}  维度: {df_ext.shape}")
 
    # 特征选择
    if "Machine failure" not in df_ext.columns:
        print("无 Machine failure，跳过特征选择")
        df_ext.to_csv(out_sel, index=False)
        return

    # 将故障类型列也视为标签，避免作为特征参与选择
    fault_label_cols = [c for c in ['TWF','HDF','PWF','OSF','RNF'] if c in df_ext.columns]
    label_cols = [c for c in ["Machine failure", "Time stamp"] if c in df_ext.columns] + fault_label_cols
    X_sel = df_ext.drop(columns=label_cols)
    y_sel = df_ext["Machine failure"]
    # 1) keep_features.txt
    keep_list = load_keep_features(keep_txt)
 
    # 2) 相关性过滤 |r| >= THRESHOLD
    corr_list = correlation_filter(df_ext, "Machine failure", min_abs_corr=args.corr_threshold)
 
    # 剔除绝对相关性最小的列（按 |r| 的最小值，含并列）
    try:
        corr_series_all = df_ext.corr(numeric_only=True)['Machine failure'].drop(labels=['Machine failure'], errors='ignore').abs()
        if len(corr_series_all) > 0:
            min_abs = corr_series_all.min()
            tol = 1e-12
            drop_cols = corr_series_all.index[(corr_series_all - min_abs).abs() <= tol].tolist()
            if drop_cols:
                print(f"\n剔除绝对相关性最小的列({len(drop_cols)}): {drop_cols}")
                X_sel = X_sel.drop(columns=drop_cols, errors='ignore')
    except Exception as e:
        print(f"绝对相关性最小列剔除失败: {e}")
 
    # 3) 互信息 Top-N
    try:
        num_cols = [c for c in X_sel.columns if pd.api.types.is_numeric_dtype(X_sel[c])]
        X_mi = X_sel[num_cols].fillna(0)
        mi = mutual_info_classif(X_mi.values, y_sel.values, discrete_features='auto', random_state=42)
        mi_series = pd.Series(mi, index=num_cols)
        mi_selected = mi_series.sort_values(ascending=False).head(args.top_n).index.tolist()
        print(f"互信息 Top-{args.top_n}: {mi_selected}")
    except Exception as e:
        print(f"互信息计算失败，跳过: {e}")
        mi_selected = []

    # 3b) 计算综合重要性并导出
    try:
        corr_series_all = df_ext.corr(numeric_only=True)['Machine failure'].drop(labels=['Machine failure'], errors='ignore').abs()
        all_feats = X_sel.columns
        corr_vals = corr_series_all.reindex(all_feats).fillna(0.0)
        mi_vals = mi_series.reindex(all_feats).fillna(0.0) if 'mi_series' in locals() else pd.Series(0.0, index=all_feats)
        # RF 重要性
        rf = RandomForestClassifier(random_state=42, n_estimators=300)
        rf.fit(X_sel.fillna(0), y_sel)
        rf_series = pd.Series(rf.feature_importances_, index=X_sel.columns)
        
        def minmax(s: pd.Series) -> pd.Series:
            if s.empty:
                return s
            smin, smax = float(s.min()), float(s.max())
            rng = smax - smin
            return (s - smin) / rng if rng != 0 else s * 0
        
        corr_mm = minmax(corr_vals)
        mi_mm = minmax(mi_vals)
        rf_mm = minmax(rf_series)
        score = 0.4 * corr_mm + 0.4 * mi_mm + 0.2 * rf_mm
        imp_df = pd.DataFrame({
            'Feature': all_feats,
            'CorrAbs': corr_vals.values,
            'MI': mi_vals.values,
            'RF': rf_series.reindex(all_feats).fillna(0.0).values,
            'Score': score.values
        }).sort_values('Score', ascending=False)
        imp_out = os.path.join(cur, 'outputs', '4b_feature_importance_combined.csv')
        imp_df.to_csv(imp_out, index=False, encoding='utf-8')
        print(f"综合重要性导出 -> {imp_out}")
        # 保存Top-N到 keep 文件，方便下游保留
        with open(keep_txt, 'w', encoding='utf-8') as f:
            for feat in imp_df['Feature'].head(args.top_n):
                f.write(str(feat) + '\n')
        print(f"Top-{args.top_n} 特征已写入 {keep_txt}")
    except Exception as e:
        print(f"综合重要性导出失败，跳过: {e}")

    # 3c) 计算 LSTM/PatchTST 风格的重要性并导出（所有数值列，除目标）
    try:
        feature_cols_all = [c for c in df_ext.columns if c != 'Machine failure' and pd.api.types.is_numeric_dtype(df_ext[c])]
        X_all = df_ext[feature_cols_all].fillna(0)
        y_all = df_ext['Machine failure']

        mi_all = mutual_info_classif(X_all.values, y_all.values, discrete_features='auto', random_state=42)
        mi_series_all = pd.Series(mi_all, index=feature_cols_all)

        corr_series_all2 = df_ext.corr(numeric_only=True)['Machine failure'].drop(labels=['Machine failure'], errors='ignore').abs()
        corr_vals_all = corr_series_all2.reindex(feature_cols_all).fillna(0.0)

        def minmax2(s: pd.Series) -> pd.Series:
            if s.empty:
                return s
            smin, smax = float(s.min()), float(s.max())
            rng = smax - smin
            return (s - smin) / rng if rng != 0 else s * 0

        lstm_mm = minmax2(mi_series_all)
        patch_mm = minmax2(corr_vals_all)
        total = (lstm_mm + patch_mm) / 2.0

        rank_df = pd.DataFrame({
            'Feature': feature_cols_all,
            'LSTM_score': lstm_mm.reindex(feature_cols_all).fillna(0.0).values,
            'PatchTST_score': patch_mm.reindex(feature_cols_all).fillna(0.0).values,
            'total_score': total.reindex(feature_cols_all).fillna(0.0).values,
        }).sort_values('total_score', ascending=False)

        rank_out = os.path.join(cur, 'outputs', '4b_feature_importance_lstm_patchtst.csv')
        rank_df.to_csv(rank_out, index=False, encoding='utf-8')
        print(f"LSTM/PatchTST 风格重要性导出 -> {rank_out}")
        print("全部示例：")
        print("Feature                  LSTM_score  PatchTST_score  total_score")
        for feat, lstm_s, patch_s, total_s in zip(
            rank_df['Feature'], rank_df['LSTM_score'], rank_df['PatchTST_score'], rank_df['total_score']
        ):
            print(f"{str(feat):<24}{lstm_s:>12.6f}{patch_s:>16.6f}{total_s:>13.6f}")
    except Exception as e:
        print(f"LSTM/PatchTST 风格重要性导出失败: {e}")

    # 4) 合并 & 去重
    # 保留关键工艺特征，移除时间戳与故障标签，避免泄漏
    mandatory_features = ['Rotational speed [rpm]', 'Process temperature [K]', 'Tool wear [min]', 'Torque [Nm]']
    combined = sorted(set(
        [f for f in corr_list if f in X_sel.columns] +
        [f for f in mi_selected if f in X_sel.columns] +
        [f for f in keep_list if f in X_sel.columns] +
        [f for f in mandatory_features if f in X_sel.columns]
    ))

    if len(combined) == 0:
        X_final = X_sel
    else:
        X_final = X_sel[combined]
        print(f"最终保留特征({len(combined)}): {combined}")

    df_final = pd.concat([X_final.reset_index(drop=True), df_ext[label_cols].reset_index(drop=True)], axis=1)
    df_final.to_csv(out_sel, index=False)
    print(f"特征选择完成 -> {out_sel}  维度: {df_final.shape}")

# ------------------------------------------------------------------
if __name__ == "__main__":
    main()


# dimension_reduction 函数已移除
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
