# 8_feature_selection_2.py
"""
6_feat_selection_2.py 更通用，适配 LSTM/组合数据，支持自动标签识别、相关性驱动的降维，并在可视化上提供更丰富的“指定特征集合”图。

SHAP 特征选择脚本（输出可直接用于训练的 CSV）
运行后得到：
  - 6_selected_for_train.csv   ← 下一步直接喂给 7_sliding_window.py
  - shap_feature_importance.csv
  - shap_summary_plot.png
"""

"""
python .\8_feat_selection_top10.py --input .\outputs\6_data_balanced_lstm.csv --output 8_data_feat_sel2lstm.csv
python .\8_feat_selection_top10.py --input .\outputs\6_data_balanced_comb.csv --output 8_data_feat_sel2comb.csv
"""
import os
import pandas as pd
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')  # 👉 使用无 GUI 后端，避免 Tkinter 线程报错
import matplotlib.pyplot as plt
from tqdm import tqdm, trange
from sklearn.base import clone
from matplotlib import font_manager
import seaborn as sns
import argparse

# ------------- 中文字体 -------------
font_path = 'C:/Windows/Fonts/simhei.ttf'
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ------------- 工具函数 -------------
def load_data(input_file: str) -> pd.DataFrame:
    print("开始加载数据...")
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"找不到输入文件: {input_file}")

    df = pd.read_csv(input_file)
    df = df.loc[:, ~df.columns.str.endswith('.1')]
    if 'time_stamp' in df.columns:
        df = df.drop(columns=['time_stamp'])
    if 'target' in df.columns:
        df.rename(columns={'target': 'machine_failure'}, inplace=True)
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols)
        print(f"已对 {len(cat_cols)} 个对象列执行独热编码：{cat_cols}")
    else:
        print("未发现需要独热编码的分类特征。")
    print(f"处理后数据形状: {df.shape}")
    return df

# ------------------ 数据快速检查 & 预处理 ------------------
def quick_check(df: pd.DataFrame):
    """根据快速检查表打印数据现状并给出处理建议"""
    print("\n快速检查表 (自动化扫描)：")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # 量纲差异
    ranges = df[num_cols].max() - df[num_cols].min()
    min_range = ranges.replace(0, np.nan).min()
    ratio = (ranges / (min_range if min_range != 0 else 1)).max()
    print(f"量纲差异最大比例: {ratio:.1f}x -> {'需要标准化' if ratio > 100 else '暂无'}")

    # 分布偏态 / 离群 (使用偏度衡量)
    skew_vals = df[num_cols].skew().abs()
    skew_cols = skew_vals[skew_vals > 2].index.tolist()
    print(f"偏度绝对值>2 的列: {skew_cols if skew_cols else '无'} -> {'需要变换' if skew_cols else '暂无'}")

    # 缺失 / 异常符号 (-999)
    missing = df.isna().any().sum()
    neg999 = (df == -999).any().sum()
    print(f"含缺失列数: {missing}, 含 -999 列数: {neg999} -> {'需要处理' if (missing or neg999) else '暂无'}")

    # 高相关冗余 (Pearson >0.9)
    if len(num_cols) >= 2:
        corr = df[num_cols].corr().abs()
        upper_tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        redundant_pairs = [(c1, c2) for c1 in upper_tri.columns for c2 in upper_tri.index if upper_tri.loc[c2, c1] > 0.9]
        print(f"高相关 (>0.9) 对: {len(redundant_pairs)} 组 -> {'可考虑降维' if redundant_pairs else '暂无'}")
    else:
        print("数值列不足, 跳过相关性检查")

    # 类别变量误当数值 (离散唯一值 <=20 的 int 列)
    exclude_numeric_ohe = ['TWF','HDF','PWF','OSF','RNF','Machine failure','machine_failure','Machine_failure','machine failure']
    potential_cat = [c for c in num_cols if df[c].dtype != float and df[c].nunique() <= 20 and c not in exclude_numeric_ohe]
    print(f"疑似类别型但为数值的列(排除故障/标签列): {potential_cat if potential_cat else '无'} -> {'需要重新编码' if potential_cat else '暂无'}\n")

    return {
        'needs_scaling': ratio > 100,
        'skew_cols': skew_cols,
        'needs_clean': bool(missing or neg999),
        'cat_int_cols': potential_cat
    }


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """依据 quick_check 结果执行必要的数据预处理"""
    qc = quick_check(df)

    # 处理 -999 为 NaN
    df = df.replace(-999, np.nan)

    # 填充缺失 (简单均值/众数法，可根据需求调整)
    for col in df.columns:
        if df[col].isna().any():
            if df[col].dtype == float:
                df[col] = df[col].fillna(df[col].mean())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    # 偏态列做 log1p 变换 (确保非负)
    for col in qc['skew_cols']:
        min_val = df[col].min()
        if min_val <= 0:
            df[col] = df[col] - min_val + 1
        df[col] = np.log1p(df[col])

    # 将离散整数列视为类别并 one-hot（排除标签列）
    label_candidates = ['Machine failure', 'machine_failure', 'machine failure', 'Machine_failure', 'label', 'target']
    exclude_numeric_ohe = ['TWF','HDF','PWF','OSF','RNF','Machine failure']
    if qc['cat_int_cols']:
        cat_cols = [c for c in qc['cat_int_cols'] if c not in label_candidates and c not in exclude_numeric_ohe]
        if cat_cols:
            df[cat_cols] = df[cat_cols].astype('category')
            df = pd.get_dummies(df, columns=cat_cols)
            print(f"已对 {len(cat_cols)} 个离散整数列执行独热编码：{cat_cols}")

    # 标准化数值列（除标签）
    if qc['needs_scaling']:
        scaler = StandardScaler()
        label_candidates = ['Machine failure', 'machine_failure', 'machine failure', 'Machine_failure', 'label', 'target']
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in label_candidates]
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        print(f"已对 {len(numeric_cols)} 个特征做 StandardScaler 标准化")

    return df


def calculate_shap_values(X: pd.DataFrame,
                          y: pd.Series,
                          max_samples: int = 10000):
    print("开始计算 SHAP 值...")
    if len(X) > max_samples:
        idx = np.random.choice(X.index, size=max_samples, replace=False)
        X = X.loc[idx]
        y = y.loc[idx]

    base_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )

    # 手动逐棵训练，便于后续 TreeExplainer 复用
    estimators = []
    for i in trange(base_model.n_estimators, desc="随机森林训练中", colour="cyan"):
        m = clone(base_model)
        m.set_params(n_estimators=1, warm_start=False, random_state=42 + i)
        m.fit(X, y)
        estimators.append(m.estimators_[0])

    model = base_model
    model.estimators_ = estimators
    model.classes_ = np.unique(y)
    model.n_classes_ = len(model.classes_)
    model.n_features_in_ = X.shape[1]
    model.n_outputs_ = 1

    print("计算 SHAP 值（正类概率）...")
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X, approximate=True)

    # 二分类返回 list，取正类
    if isinstance(shap_vals, list) and len(shap_vals) == 2:
        shap_vals = shap_vals[1]

    print(f"SHAP 值形状: {shap_vals.shape}")
    return shap_vals, X.columns, X


def analyze_feature_importance(shap_vals: np.ndarray,
                               feat_names: pd.Index) -> pd.DataFrame:
    """
    计算平均 |SHAP| 值并返回排序后的 DataFrame
    """
    # 如果 shap_vals 是 3D：常见为 (样本, 特征, 输出/时间步)
    if shap_vals.ndim == 3:
        importance = np.abs(shap_vals).mean(axis=(0, 2))  # 按样本与输出/时间步求均值，得到每个特征的重要性
    else:                       # 2D（样本, 特征）
        importance = np.abs(shap_vals).mean(axis=0)

    # 确保长度一致（与特征名对齐）
    importance = importance[:len(feat_names)]

    return pd.DataFrame({
        'Feature': feat_names[:len(importance)],
        'Importance': importance
    }).sort_values('Importance', ascending=False)

# 新增：基于相关性的自动降维（按与标签的相关度保留较优者）

def reduce_dimensionality(features_df: pd.DataFrame,
                          label: pd.Series,
                          corr_threshold: float = 0.95) -> pd.DataFrame:
    numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        print("数值特征不足，跳过基于相关性的降维。")
        return features_df
    corr = features_df[numeric_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    df_corr = pd.concat([features_df[numeric_cols], label.rename(label.name)], axis=1)
    try:
        label_corr = df_corr.corr().abs()[label.name].drop(labels=[label.name], errors='ignore')
    except Exception:
        label_corr = pd.Series(index=numeric_cols, dtype=float)
    drop_cols = set()
    for c1 in upper.columns:
        for c2 in upper.index:
            val = upper.loc[c2, c1]
            if pd.notna(val) and val > corr_threshold:
                lc1 = label_corr.get(c1, np.nan)
                lc2 = label_corr.get(c2, np.nan)
                if np.isnan(lc1) and np.isnan(lc2):
                    drop_cols.add(c2)
                elif (lc1 if not np.isnan(lc1) else -1) >= (lc2 if not np.isnan(lc2) else -1):
                    drop_cols.add(c2)
                else:
                    drop_cols.add(c1)
    if drop_cols:
        print(f"基于相关性的降维：移除 {len(drop_cols)} 列（阈值 {corr_threshold}），示例: {list(drop_cols)[:8]}")
    else:
        print("未发现高相关冗余，跳过降维。")
    return features_df.drop(columns=list(drop_cols), errors='ignore')

def save_selected_dataset(df: pd.DataFrame,
                          selected: list,
                          output_file_name: str,
                          label_col: str = 'machine_failure'):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.dirname(output_file_name):
        out_path = os.path.join(current_dir, output_file_name)
    else:
        out_dir = os.path.join(current_dir, 'outputs2')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, output_file_name)
    # 保证标签列统一为 'Machine failure'
    if label_col != 'Machine failure':
        if 'Machine failure' not in df.columns and label_col in df.columns:
            df['Machine failure'] = df[label_col]
        # 使用统一标签名
        label_col = 'Machine failure' if 'Machine failure' in df.columns else label_col
    # 强制保留故障子类型列
    required_fault_cols = ['TWF','HDF','PWF','OSF','RNF']
    keep_cols = [c for c in required_fault_cols if c in df.columns]
    # 根据原始列顺序构建最终列集（去重）
    final_cols = [c for c in df.columns if (c in selected or c in keep_cols or c == label_col)]
    df[final_cols].to_csv(out_path, index=False)
    print("训练前输入文件已生成：", out_path)
    print("包含故障列保留：", keep_cols + [label_col])
    print("下一步：python 6b_data_split.py\n")


def plot_correlation_matrices(df: pd.DataFrame, prefix: str = ''):
    """绘制 Pearson 与 Spearman 相关系数热力图"""
    import seaborn as sns
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) < 2:
        print("数值特征不足，跳过相关性绘图。")
        return
    corr_methods = {
        'Pearson': df[num_cols].corr(method='pearson'),
        'Spearman': df[num_cols].corr(method='spearman')
    }
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs2')
    for name, mat in corr_methods.items():
        plt.figure(figsize=(12, 10))
        sns.heatmap(mat, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title(f'{name} 相关系数热力图 ({prefix})')
        plt.tight_layout()
        file_name = f'correlation_matrix_{name}_{prefix}.png' if prefix else f'correlation_matrix_{name}.png'
        plt.savefig(os.path.join(out_dir, file_name), dpi=300)
        plt.close()
        print(f'{name} 热力图已保存: {file_name}')


# ------------- 主流程 -------------
def main():
    parser = argparse.ArgumentParser(description='SHAP Feature Selection Script')
    parser.add_argument('--input', type=str, default=os.path.join('outputs', '5_data_balanced.csv'),
                        help='Input CSV file path (default: outputs/5_data_balanced.csv)')
    parser.add_argument('--output', type=str, default='6_data_feat_sel2.csv',
                        help='Output CSV file name for selected features (default: 6a_selected_for_train.csv)')
    args = parser.parse_args()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(current_dir, args.input)

    # 日志：数据集类型推断
    dataset_desc = 'LSTM平衡集' if 'lstm' in args.input.lower() else '数据集'
    print(f"执行脚本检查{dataset_desc}：{args.input}")

    with tqdm(total=7, desc='整体进度', colour='green') as bar:
        # 1) 加载
        bar.set_description('加载数据')
        df = load_data(input_file)
        # 进行快速检查和预处理
        df = preprocess_data(df)
        print(f"处理后的数据形状: {df.shape}")
        bar.update(1)

        # 新增：若缺失 _DIFF1 列则在此构造，以便纳入特征选择和相关性分析
        diff_bases = ['air_temperature', 'process_temperature', 'rotational_speed', 'torque', 'tool_wear']
        for base in diff_bases:
            if base in df.columns and f'{base}_DIFF1' not in df.columns:
                df[f'{base}_DIFF1'] = df[base].diff().fillna(0)

        # 重新绘制相关性热力图（含差分）
        plot_correlation_matrices(df, prefix='含差分')
        bar.update(1)

        # 2) 检查标签（自动识别常见列名）
        label_candidates = [
            'Machine failure', 'machine_failure', 'machine failure',
            'Machine_failure', 'label', 'target'
        ]
        label_col = next((c for c in label_candidates if c in df.columns), None)
        if label_col is None:
            raise ValueError("数据中缺少标签列（支持: Machine failure / machine_failure / label / target）")
        # 统一标签列名为 'Machine failure'，便于下游兼容
        if label_col != 'Machine failure':
            df['Machine failure'] = df[label_col]
            label_col = 'Machine failure'
        print(f"检测到标签列: {label_col}")
        label = df[label_col]
        # 显式移除时间列，避免进入模型特征
        time_cols = [c for c in df.columns if c.lower().replace('_',' ').replace('-',' ') in ['time stamp','timestamp','time step','timestep']]
        drop_cols = [label_col] + time_cols
        features_df = df.drop(columns=drop_cols)
        print(f"特征列数: {features_df.shape[1]}，样本数: {features_df.shape[0]}")
        # 新增：自动降维（高相关冗余）
        before_n = features_df.shape[1]
        features_df = reduce_dimensionality(features_df, label, corr_threshold=0.95)
        after_n = features_df.shape[1]
        if after_n != before_n:
            print(f"降维后特征数: {after_n}（原 {before_n}）")
        bar.update(1)

        # 3) SHAP
        bar.set_description('计算 SHAP')
        shap_vals, feat_names, X_sample = calculate_shap_values(features_df, label)
        bar.update(1)

        # 4) 分析重要性
        bar.set_description('分析重要性')
        importance_df = analyze_feature_importance(shap_vals, feat_names)
        bar.update(1)

        # 5) 保存完整排名
        rank_path = os.path.join(current_dir, 'outputs2', '8_shap_feature_importance.csv')
        importance_df.to_csv(rank_path, index=False)
        bar.update(1)

        # 6) 筛选 & 保存训练文件
        bar.set_description('筛选特征')
        # 方案：Top-K（可根据需要改为累计阈值）
        K = min(10, len(importance_df))
        selected = importance_df.head(K)['Feature'].tolist()

        # 强制包含关键工况与故障类型特征（含各时间步与 OHE 展开）
        required_features_base = [
            'torque', 'rotational_speed', 'process_temperature', 'air_temperature'
        ]

        for base_feat in required_features_base:
            for col in df.columns:
                # 包含原始、时间步扩展（*_t#）以及独热编码展开（base_feat_*）
                if (
                    col == base_feat or
                    col.startswith(f'{base_feat}_t') or
                    col.startswith(f'{base_feat}_')
                ):
                    if col not in selected:
                        selected.append(col)
        
        # 强制保留故障类型列
        required_fault_cols = ['TWF','HDF','PWF','OSF','RNF']
        for c in required_fault_cols:
            if c in df.columns and c not in selected:
                selected.append(c)
        
        # 重新排序 selected 列表，使其与原始 df 的列顺序保持一致，同时确保标签列不在其中
        original_features = [c for c in df.columns if c != label_col]
        selected_ordered = [f for f in original_features if f in selected]
        selected = selected_ordered
        print(f"最终选择特征数: {len(selected)}（Top-{K} + 保留关键工况）")
        save_selected_dataset(df, selected, args.output, label_col=label_col)
        bar.update(1)

        # 7) 绘图（可选）
        max_display = min(30, X_sample.shape[1])

        # 指定展示的基础特征集合（含派生匹配）
        focus_bases = [
            'torque', 'rotational_speed', 'process_temperature', 'air_temperature',
            'HDF', 'PWF', 'RNF', 'TRF', 'OSF', 'TWF'
        ]
        def _norm(s):
            return ''.join(ch.lower() for ch in str(s) if ch.isalnum())
        cols = list(X_sample.columns)
        focus_norms = [_norm(b) for b in focus_bases]
        plot_cols = [c for c in cols if any(n in _norm(c) or _norm(c).startswith(n) for n in focus_norms)]
        missing_bases = [b for b in focus_bases if not any(_norm(b) in _norm(c) or _norm(c).startswith(_norm(b)) for c in cols)]
        if missing_bases:
            print(f"以下基础特征未在当前特征列中找到（可能被移除或重命名）: {missing_bases}")
            if 'time_stamp' in missing_bases:
                print("提示：time_stamp 非模型特征，加载时已移除，故不在 SHAP 可视化中。")

        if not plot_cols:
            print("指定展示特征未匹配到任何列，回退到 Top-10 全局展示。")
            plot_cols = cols[:max_display]

        # 裁剪 shap 值与特征到指定列
        col_to_idx = {c: i for i, c in enumerate(cols)}
        idxs = [col_to_idx[c] for c in plot_cols]
        plot_X = X_sample[plot_cols]
        plot_shap = shap_vals[:, idxs] if shap_vals.ndim == 2 else shap_vals[:, idxs, ]
        plot_shap_2d = plot_shap if plot_shap.ndim == 2 else plot_shap.mean(axis=2)

        # 柱状图（指定特征集合）
        print(f"生成指定特征柱状图（共 {len(plot_cols)} 列）")
        plt.figure(figsize=(16, 10))
        shap.summary_plot(plot_shap_2d, plot_X, show=False, max_display=min(max_display, len(plot_cols)), plot_type='bar')
        plt.title('SHAP 指定特征重要性（柱状图）', fontsize=14)
        plt.xlabel('平均 |SHAP| 值（重要性）', fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plot_path_bar = os.path.join(current_dir, 'outputs2', '8_shap_summary_bar_focus.png')
        plt.savefig(plot_path_bar, dpi=300, bbox_inches='tight', pad_inches=0.2)
        plt.close()
        print(f"已保存：{plot_path_bar}")

        # 点图（指定特征集合）
        print(f"生成指定特征点图（含方向/取值颜色，{len(plot_cols)} 列）")
        plt.figure(figsize=(18, 12))
        shap.summary_plot(plot_shap_2d, plot_X, show=False, max_display=min(max_display, len(plot_cols)), plot_type='dot')
        plt.title('SHAP 指定特征重要性（点图）', fontsize=14)
        plt.xlabel('SHAP 值（对模型输出的影响：方向与强度）', fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plot_path_dot = os.path.join(current_dir, 'outputs2', '8_shap_summary_dot_focus.png')
        plt.savefig(plot_path_dot, dpi=300, bbox_inches='tight', pad_inches=0.2)
        plt.close()
        print(f"已保存：{plot_path_dot}")


if __name__ == '__main__':
    main()