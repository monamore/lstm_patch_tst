# 8_feature_selection_2.py
"""
SHAP 特征选择脚本（输出可直接用于训练的 CSV）
运行后得到：
  - 6_selected_for_train.csv   ← 下一步直接喂给 7_sliding_window.py
  - shap_feature_importance.csv
  - shap_summary_plot.png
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
    print("📂 开始加载数据...")
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"❌ 找不到输入文件: {input_file}")

    df = pd.read_csv(input_file)
    # 去掉重复列（以 .1 结尾）
    df = df.loc[:, ~df.columns.str.endswith('.1')]

    # 移除 time_stamp 列，因为它不是模型特征
    if 'time_stamp' in df.columns:
        df = df.drop(columns=['time_stamp'])

    # ← 新增：统一标签列名
    if 'target' in df.columns:
        df.rename(columns={'target': 'machine_failure'}, inplace=True)
    # 简单独热处理（如有对象列）
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols)
    else:
        print("✅ 未发现需要独热编码的分类特征。")

    print(f"处理后数据形状: {df.shape}")
    return df

# ------------------ 数据快速检查 & 预处理 ------------------
def quick_check(df: pd.DataFrame):
    """根据快速检查表打印数据现状并给出处理建议"""
    print("\n📋 快速检查表 (自动化扫描)：")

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
    potential_cat = [c for c in num_cols if df[c].dtype != float and df[c].nunique() <= 20 and c != 'machine_failure']
    print(f"疑似类别型但为数值的列: {potential_cat if potential_cat else '无'} -> {'需要重新编码' if potential_cat else '暂无'}\n")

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

    # 将离散整数列视为类别并 one-hot
    if qc['cat_int_cols']:
        df[qc['cat_int_cols']] = df[qc['cat_int_cols']].astype('category')
        df = pd.get_dummies(df, columns=qc['cat_int_cols'])

    # 标准化数值列（除标签）
    if qc['needs_scaling']:
        scaler = StandardScaler()
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != 'machine_failure']
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        print(f"🔄 已对 {len(numeric_cols)} 个特征做 StandardScaler 标准化")

    return df


def calculate_shap_values(X: pd.DataFrame,
                          y: pd.Series,
                          max_samples: int = 10000):
    print("🌲 开始计算 SHAP 值...")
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
    for i in trange(base_model.n_estimators, desc="🌲 随机森林训练中", colour="cyan"):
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

    print("🧮 计算 SHAP 值（正类概率）...")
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
    # 如果 shap_vals 是 3D（样本, 时间步, 特征）→ 先按样本+时间步平均
    if shap_vals.ndim == 3:
        importance = np.abs(shap_vals).mean(axis=(0, 1))
    else:                       # 2D（样本, 特征）
        importance = np.abs(shap_vals).mean(axis=0)

    # 确保长度一致
    importance = importance[:len(feat_names)]

    return pd.DataFrame({
        'Feature': feat_names[:len(importance)],
        'Importance': importance
    }).sort_values('Importance', ascending=False)

def save_selected_dataset(df: pd.DataFrame,
                          selected: list,
                          output_file_name: str,
                          label_col: str = 'machine_failure'):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 如果用户已在文件名中包含路径（例如 outputs/x.csv），则直接使用该相对路径；
    # 否则默认写入当前脚本同级 outputs 目录
    if os.path.dirname(output_file_name):
        out_path = os.path.join(current_dir, output_file_name)
    else:
        out_dir = os.path.join(current_dir, 'outputs')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, output_file_name)

    df[selected + [label_col]].to_csv(out_path, index=False)
    print("✅ 训练前输入文件已生成：", out_path)
    print("👉 下一步：python 6b_data_split.py\n")


def plot_correlation_matrices(df: pd.DataFrame, prefix: str = ''):
    """绘制 Pearson 与 Spearman 相关系数热力图"""
    import seaborn as sns
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) < 2:
        print("⚠️ 数值特征不足，跳过相关性绘图。")
        return

    corr_methods = {
        'Pearson': df[num_cols].corr(method='pearson'),
        'Spearman': df[num_cols].corr(method='spearman')
    }

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
    for name, mat in corr_methods.items():
        plt.figure(figsize=(12, 10))
        sns.heatmap(mat, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
        plt.title(f'{name} 相关系数热力图 ({prefix})')
        plt.tight_layout()
        file_name = f'correlation_matrix_{name}_{prefix}.png' if prefix else f'correlation_matrix_{name}.png'
        plt.savefig(os.path.join(out_dir, file_name), dpi=300)
        plt.close()
        print(f'✅ {name} 热力图已保存: {file_name}')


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

    with tqdm(total=7, desc='整体进度', colour='green') as bar:
        # 1) 加载
        bar.set_description('📂 加载数据')
        df = load_data(input_file)
        # 进行快速检查和预处理
        df = preprocess_data(df)
        bar.update(1)

        # 新增：若缺失 _DIFF1 列则在此构造，以便纳入特征选择和相关性分析
        diff_bases = ['air_temperature', 'process_temperature', 'rotational_speed', 'torque', 'tool_wear']
        for base in diff_bases:
            if base in df.columns and f'{base}_DIFF1' not in df.columns:
                df[f'{base}_DIFF1'] = df[base].diff().fillna(0)

        # 重新绘制相关性热力图（含差分）
        plot_correlation_matrices(df, prefix='含差分')
        bar.update(1)

        # 2) 检查标签
        if 'machine_failure' not in df.columns:
            raise ValueError("❌ 数据中缺少 'machine_failure' 列")
        label = df['machine_failure']
        features_df = df.drop(columns=['machine_failure'])
        bar.update(1)

        # 3) SHAP
        bar.set_description('🌲 计算 SHAP')
        shap_vals, feat_names, X_sample = calculate_shap_values(features_df, label)
        bar.update(1)

        # 4) 分析重要性
        bar.set_description('📊 分析重要性')
        importance_df = analyze_feature_importance(shap_vals, feat_names)
        bar.update(1)

        # 5) 保存完整排名
        rank_path = os.path.join(current_dir, 'outputs', '8_shap_feature_importance.csv')
        importance_df.to_csv(rank_path, index=False)
        bar.update(1)

        # 6) 筛选 & 保存训练文件
        bar.set_description('✂️ 筛选特征')
        # 方案：Top-K（可根据需要改为累计阈值）
        K = min(30, len(importance_df))
        selected = importance_df.head(K)['Feature'].tolist()

        # 强制包含 rotational_speed, process_temperature, torque, air_temperature 的所有时间步特征
        # 确保模型所需的特征维度匹配
        required_features_base = ['torque', 'rotational_speed', 'process_temperature', 'air_temperature', 'time_stamp']

        for base_feat in required_features_base:
            for col in df.columns:
                # 检查原始特征名或其时间步变体
                if col == base_feat or col.startswith(f'{base_feat}_t'):
                    if col not in selected:
                        selected.append(col)
        
        # 重新排序 selected 列表，使其与原始 df 的列顺序保持一致，同时确保 machine_failure 不在其中
        original_features = [c for c in df.columns if c != 'machine_failure']
        selected_ordered = [f for f in original_features if f in selected]
        selected = selected_ordered
        save_selected_dataset(df, selected, args.output, label_col='machine_failure')
        bar.update(1)

        # 7) 绘图（可选）
        plt.figure(figsize=(12, 6))
        shap.summary_plot(shap_vals, X_sample, show=False)
        plot_path = os.path.join(current_dir, 'outputs', '8_shap_summary_plot.png')
        plt.savefig(plot_path, bbox_inches='tight')
        print("✅ SHAP 图已保存：", plot_path)


if __name__ == '__main__':
    main()