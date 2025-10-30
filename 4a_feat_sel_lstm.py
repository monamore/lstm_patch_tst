"""
3_data_denoise.csv作为输入，
step1: 通过基于统计的方法进行初步筛选，使用方差阈值法移除方差较小的特征
step2: 根据特征和目标变量之间的相关系数，以此筛选出与目标变量相关性较高的特征
step3: 进入基于模型的特征重要性评估阶段，利用LSTM模型训练过程中评估的特征重要性，筛选出对模型性能贡献较大的特征
step4: 并结合随机森林或梯度提升机等模型进一步验证特征的重要性，确保筛选结果的可靠性
"""

"""
python 4a_feat_sel_lstm.py --top_n 10 --var_threshold 0.0 --corr_threshold 0.2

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
    parser = argparse.ArgumentParser(description='基于LSTM的特征选择')
    parser.add_argument('--input', type=str, required=True, help='输入文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出文件路径')
    parser.add_argument('--top_n', type=int, default=10, help='保留的特征数量')
    parser.add_argument('--var_threshold', type=float, default=0.0, help='方差阈值')
    parser.add_argument('--corr_threshold', type=float, default=0.2, help='相关性阈值')
    args = parser.parse_args()

    cur = os.path.dirname(os.path.abspath(__file__))
    in_csv = args.input
    out_ext = os.path.join(os.path.dirname(args.output), "4a_data_feat_extractedLstm.csv")  #特征提取
    out_sel = args.output #特征选择
    
    # 确保输出目录存在
    output_dir = os.path.dirname(out_sel)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    keep_txt = os.path.join(output_dir, "keep_feat_lstm.txt")

    # 读数据
    df = pd.read_csv(in_csv)
    # 统一列名到指定格式（保留大小写与空格），输出中仅保留一个故障列：Machine failure
    # 标签列：如存在 machine_failure，重命名为 Machine failure；如存在其它变体，也统一为 Machine failure
    mf_candidates = [c for c in df.columns if ('machine' in c.lower() and 'failure' in c.lower())]
    if 'Machine failure' in df.columns:
        df['Machine failure'] = pd.to_numeric(df['Machine failure'], errors='coerce').fillna(0).astype(int)
        # 删除任何其它别名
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

    # 时间戳列：统一为 'Time stamp'（保留大小写与空格），值转为秒级数值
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

    # 新增：统一故障类型列命名，保留 TWF/HDF/PWF/OSF/RNF
    fault_map = {c: c.upper() for c in df.columns if c.lower() in ['twf','hdf','pwf','osf','rnf']}
    if fault_map:
        df.rename(columns=fault_map, inplace=True)

    # 保持原始命名的类别列并哈希：Product ID, Type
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
    # 根据实际存在的列动态抽取，避免缺失列导致的 KeyError
    available_orig_cols = [c for c in orig_cols if c in df.columns]
    orig = df[available_orig_cols].copy()
    X_raw = df.drop(columns=available_orig_cols)
    # 将非数值列统一哈希映射为整数，便于后续数值处理
    for col in X_raw.select_dtypes(include=['object']).columns:
        X_raw[col] = X_raw[col].astype(str).apply(hash_string_to_int)
    # 仅在存在 Machine failure 时构造标签列；Time stamp 可选
    if "Machine failure" in orig.columns:
        y = orig[["Machine failure"] + (["Time stamp"] if "Time stamp" in orig.columns else [])]
    else:
        y = pd.Series(np.zeros(len(df)), name="Machine failure")

    # 特征提取阶段
    # 方差阈值过滤
    X_filtered = variance_threshold_filter(X_raw, threshold=args.var_threshold)

    # 直接使用方差过滤后的特征，无降维
    X_ext = X_filtered.copy()
    df_ext = pd.concat([orig.reset_index(drop=True), X_ext.reset_index(drop=True)], axis=1)
    # 规范故障类型与标签到 0/1 整数
    for c in ['TWF','HDF','PWF','OSF','RNF','Machine failure']:
       if c in df_ext.columns:
            df_ext[c] = pd.to_numeric(df_ext[c], errors='coerce').fillna(0).astype(int)
    df_ext.to_csv(out_ext, index=False)
    print(f"特征提取完成 -> {out_ext}  维度: {df_ext.shape}")

    # 特征选择
    # 将故障类型列也视为标签（派生标签），避免作为特征引入泄漏
    fault_label_cols = [c for c in ['TWF','HDF','PWF','OSF','RNF'] if c in df_ext.columns]
    label_cols = [c for c in ["Machine failure", "Time stamp"] if c in df_ext.columns] + fault_label_cols
    if "Machine failure" not in label_cols:
        print("无 Machine failure")
        df_ext.to_csv(out_sel, index=False)
        return

    X_sel = df_ext.drop(columns=label_cols)
    y_sel = df_ext[label_cols]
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

    # 3) 合并 & 去重
    # 强制保留关键工艺特征（去除故障类型列，避免标签泄漏）
    mandatory_features = ['Rotational speed [rpm]', 'Process temperature [K]', 'Tool wear [min]', 'Torque [Nm]']

    # 互信息过滤
    mi_scores = mutual_info_classif(X_sel, y_sel['Machine failure'])
    mi_series = pd.Series(mi_scores, index=X_sel.columns)
    mi_selected = mi_series.nlargest(args.top_n).index.tolist()

    # 3b) 计算综合重要性并导出（相关性绝对值 + 互信息 + RF）
    try:
        corr_series_all = df_ext.corr(numeric_only=True)['Machine failure'].drop(labels=['Machine failure'], errors='ignore').abs()
        all_feats = X_sel.columns
        corr_vals = corr_series_all.reindex(all_feats).fillna(0.0)
        mi_vals = mi_series.reindex(all_feats).fillna(0.0)
        # RF 重要性
        rf = RandomForestClassifier(random_state=42, n_estimators=300)
        rf.fit(X_sel.fillna(0), y_sel['Machine failure'])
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
        imp_out = os.path.join(output_dir, '4a_feature_importance_combined.csv')
        imp_df.to_csv(imp_out, index=False, encoding='utf-8')
        print(f"综合重要性导出 -> {imp_out}")
        # 保存Top-N到 keep 文件，便于后续强制保留
        with open(keep_txt, 'w', encoding='utf-8') as f:
            for feat in imp_df['Feature'].head(args.top_n):
                f.write(str(feat) + '\n')
        print(f"Top-{args.top_n} 特征已写入 {keep_txt}")
    except Exception as e:
        print(f"综合重要性导出失败，跳过: {e}")

    # 修改后的特征合并逻辑（加入 keep_list + 强制保留）
    combined = sorted(set(
        [f for f in corr_list if f in X_sel.columns] +
        [f for f in mi_selected if f in X_sel.columns] +
        [f for f in load_keep_features(keep_txt) if f in X_sel.columns] +
        [f for f in mandatory_features if f in X_sel.columns]
    ))

    if len(combined) == 0:
        print("没有特征满足选择条件，保留所有原始特征。")
        X_final = X_sel
    else:
        X_final = X_sel[combined]
        print(f"最终保留特征({len(combined)}): {combined}")

    df_final = pd.concat([X_final.reset_index(drop=True), y_sel.reset_index(drop=True)], axis=1)
    df_final.to_csv(out_sel, index=False)
    print(f"特征选择完成 -> {out_sel}  维度: {df_final.shape}")

# ------------------------------------------------------------------
if __name__ == "__main__":
    main()


# dimension_reduction 函数已移除