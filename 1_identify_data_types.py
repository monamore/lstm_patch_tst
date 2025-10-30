"""数据转换、数据清洗
step1. 输入ai4i2020_dataset.csv，去除Product ID 和Type列
step2. 重命名数据集列名
step3. 进行相关性分析，剔除冗余
step4. 需要生成各种分析，并且图上显示各特征和目标变量的中文名称：
        1） 数值型特征分布直方图
        2） 特征分布分析波形图
        3） 分类特征离散图
        4） 异常变量分布箱线图
        5） 异常变量分布直方图
        6） 皮尔逊相关系数热力图
        7） 斯皮尔曼秩相关系数热力图
        8） 特征“转速”数据处理后转速异常值分布图
        9） 数据处理后工具磨损异常值分布图
        10）数据转换前后分布对比
step5. 保存1_data_convert.csv， keep_feature.txt
"""
#执行命令
# python 1_identify_data_types.py --label_corr_th 0.05 --redundant_th 0.9 --iqr_k 1.5 

import os
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import argparse

#python 1_identify_data_types.py --label_corr_th 0.08 --redundant_th 0.85 --iqr_k 2.0 --focus "rotational_speed,tool_wear,torque" 
# 加载数据集
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, 'ai4i2020_dataset.csv')
data = pd.read_csv(file_path)

# 删除 'Product ID' 和 'Type' 列
data = data.drop(columns=['Product ID', 'Type'])

# 设置随机种子以确保结果可复现
random_state = 42

# 1.2 单独保存原始特征列并重命名
# 删除Product ID和Type列
if 'Product ID' in data.columns:
    data = data.drop(columns=['Product ID'])
if 'Type' in data.columns:
    data = data.drop(columns=['Type'])

# 重命名列
column_mapping = {
    'UDI': 'udi',
    'Air temperature [K]': 'air_temperature',
    'Process temperature [K]': 'process_temperature',
    'Rotational speed [rpm]': 'rotational_speed',
    'Torque [Nm]': 'torque',
    'Tool wear [min]': 'tool_wear',
    'Machine failure': 'machine_failure',
    'TWF': 'twf',
    'HDF': 'hdf',
    'PWF': 'pwf',
    'OSF': 'osf',
    'RNF': 'rnf'
}

# 创建副本并重命名列
original_features = data.copy()
original_features = original_features.rename(columns=column_mapping)

# 创建outputs目录（如果不存在）
os.makedirs(os.path.join(current_dir, 'outputs'), exist_ok=True)

# 保存到CSV文件
output_convert = os.path.join(current_dir, 'outputs', '1_data_convert.csv')
original_features.to_csv(output_convert, index=False)

# ------------- 关联性验证 -------------
# 已经在前面导入了seaborn和matplotlib，这里不需要重复导入

def correlation_check(df: pd.DataFrame,
                      label_col: str = 'machine_failure',
                      save_dir: str = None) -> None:
    """数值特征的相关性矩阵 + 与标签关联强度（中文）"""

    # 中文字体配置
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
    plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

    # 移除product_id和type列
    if 'product_id' in df.columns:
        df = df.drop(columns=['product_id'])
    if 'type' in df.columns:
        df = df.drop(columns=['type'])

    numeric_df = df.select_dtypes(include='number')
    # 1. 英文 → 中文 映射表
    zh_map = {
        'udi':                  '唯一设备标识',
        'air_temperature':      '空气温度',
        'process_temperature':  '工艺温度',
        'rotational_speed':     '转速',
        'torque':               '扭矩',
        'tool_wear':            '刀具磨损',
        'machine_failure':      '机器故障',
        'twf': 'TWF故障',
        'hdf': 'HDF故障',
        'pwf': 'PWF故障',
        'osf': 'OSF故障',
        'rnf': 'RNF故障'
    }
    
    # 2. 替换列名 & 索引
    corr_mat = numeric_df.corr()
    corr_mat = corr_mat.rename(index=zh_map, columns=zh_map)

    # 绘制第一种热力图：完整相关性矩阵
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_mat,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                square=True,
                linewidths=.5,
                cbar_kws={"shrink": .8})
    plt.title("特征相关性矩阵（全部特征）", fontsize=16)
    plt.tight_layout()

    if save_dir:
        os.makedirs(os.path.join(save_dir, "outputs"), exist_ok=True)
        plt.savefig(os.path.join(save_dir, "outputs", "correlation_matrix_全部特征.png"), dpi=300)
    plt.show()
    
    # 绘制第二种热力图：与目标变量相关性最高的特征
    # 获取与目标变量相关性最高的前8个特征
    zh_label = zh_map.get(label_col, '机器故障')
    label_corr = corr_mat[zh_label].drop(zh_label).abs().sort_values(ascending=False)
    top_features = label_corr.head(8).index.tolist()
    top_features.append(zh_label)  # 添加目标变量
    
    # 创建子相关矩阵
    top_corr_mat = corr_mat.loc[top_features, top_features]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(top_corr_mat,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                square=True,
                linewidths=.5,
                cbar_kws={"shrink": .8})
    plt.title("与目标变量相关性最高的特征热力图", fontsize=16)
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, "outputs", "correlation_matrix_重要特征.png"), dpi=300)
    plt.show()

    # 与标签的绝对相关度
    label_corr = corr_mat[zh_label].drop(zh_label).abs().sort_values(ascending=False)
    print("\n📊 与标签的绝对相关度（Top-10000）：")
    print(label_corr.head(10000))

    # 3. 强相关特征对（|r| >= 0.9）
    high_corr = corr_mat.where(np.triu(np.ones(corr_mat.shape, dtype=bool), k=1))
    high_pairs = [(idx, col) for idx in high_corr.index for col in high_corr.columns
                  if abs(high_corr.loc[idx, col]) >= 0.9]
    if high_pairs:
        print("\n⚠️  发现强相关(|r|≥0.9)特征对：")
        for f1, f2 in high_pairs:
            print(f"   {f1}  ↔  {f2}  (r={corr_mat.loc[f1, f2]:.3f})")
    else:
        print("\n✅ 未检测到 |r|≥0.9 的强相关特征对。")


# ------------- 主流程末尾调用 -------------
# ------------- 主流程末尾调用 -------------
# 确保outputs目录存在
os.makedirs(os.path.join(current_dir, 'outputs'), exist_ok=True)

# 调用相关性分析函数
correlation_check(original_features, label_col='machine_failure', save_dir=current_dir)

# 输出信息
print("\n✅ 数据处理完成")
print(f"✅ 数据集标签列名已转换")
print(f"✅ 文件已保存至：{output_convert}")

# ===== 新增：中文映射与可视化/分析工具函数 =====
ZH_MAP_EXTRA = {
    'udi': '唯一设备标识',
    'air_temperature': '空气温度',
    'process_temperature': '工艺温度',
    'rotational_speed': '转速',
    'torque': '扭矩',
    'tool_wear': '刀具磨损',
    'machine_failure': '机器故障',
    'twf': 'TWF故障',
    'hdf': 'HDF故障',
    'pwf': 'PWF故障',
    'osf': 'OSF故障',
    'rnf': 'RNF故障'
}
 
# ===== 新增：命令行参数 =====
parser = argparse.ArgumentParser(description='Step1: 数据识别/可视化/冗余剔除')
parser.add_argument('--label_corr_th', type=float, default=0.05, help='与标签绝对相关度阈值 (默认0.05)')
parser.add_argument('--redundant_th', type=float, default=0.9, help='冗余阈值 |r|≥redundant_th (默认0.9)')
parser.add_argument('--iqr_k', type=float, default=1.5, help='IQR异常判定系数k (默认1.5)')
parser.add_argument('--focus', type=str, default='rotational_speed,tool_wear,torque', help='关注变量列表，逗号分隔')
parser.add_argument('--all_continuous', action='store_true', help='将关注变量扩展为所有连续型特征')
args = parser.parse_args()

def _zh(col: str) -> str:
     return ZH_MAP_EXTRA.get(col, col)


def _ensure_outdir(base_dir: str) -> str:
     out_dir = os.path.join(base_dir, 'outputs')
     os.makedirs(out_dir, exist_ok=True)
     return out_dir


def _iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
     q1, q3 = s.quantile([0.25, 0.75])
     iqr = q3 - q1
     lower = q1 - k * iqr
     upper = q3 + k * iqr
     return (s < lower) | (s > upper)


def generate_numeric_histograms(df: pd.DataFrame, base_dir: str) -> None:
     out_dir = _ensure_outdir(base_dir)
     plt.rcParams['font.sans-serif'] = ['SimHei']
     plt.rcParams['axes.unicode_minus'] = False
     numeric_cols = df.select_dtypes(include='number').columns.tolist()
     # 仅连续型：去除ID/布尔型/离散值过少的列
     cont_cols = [c for c in numeric_cols if c not in ['udi'] and df[c].nunique() > 20]
     for col in cont_cols:
         plt.figure(figsize=(6, 4))
         sns.histplot(df[col].dropna(), kde=True, bins=40, color='#3b82f6')
         plt.title(f"{_zh(col)} 分布直方图")
         plt.xlabel(_zh(col))
         plt.ylabel('频数')
         plt.tight_layout()
         plt.savefig(os.path.join(out_dir, f"数值型直方图_{_zh(col)}.png"), dpi=200)
         plt.close()


def generate_waveform_plots(df: pd.DataFrame, base_dir: str) -> None:
     out_dir = _ensure_outdir(base_dir)
     plt.rcParams['font.sans-serif'] = ['SimHei']
     plt.rcParams['axes.unicode_minus'] = False
     plot_df = df.copy()
     if 'udi' in plot_df.columns:
         plot_df = plot_df.sort_values('udi')
     numeric_cols = plot_df.select_dtypes(include='number').columns.tolist()
     cont_cols = [c for c in numeric_cols if c not in ['udi'] and plot_df[c].nunique() > 20]
     # 控制点数，上限约2000
     step = max(1, len(plot_df) // 2000)
     xs = np.arange(0, len(plot_df), step)
     for col in cont_cols:
         plt.figure(figsize=(8, 3.5))
         plt.plot(xs, plot_df[col].iloc[xs].values, color='#22c55e', linewidth=1)
         plt.title(f"{_zh(col)} 分布分析波形图")
         plt.xlabel('样本索引(抽样)')
         plt.ylabel(_zh(col))
         plt.tight_layout()
         plt.savefig(os.path.join(out_dir, f"分布波形图_{_zh(col)}.png"), dpi=200)
         plt.close()


def generate_categorical_barplots(df: pd.DataFrame, base_dir: str) -> None:
    """将所有分类特征绘制在同一张图中，每个子图仅显示各类别对应的样本数量。

    - 对于每个分类特征（类别数≤10 或 dtype==object），统计每个类别的样本数。
    - 在同一张 Figure 中为所有分类特征创建子图（纵向排列）。
    - 使用散点图展示类别位置，点大小与样本数成正比，并在点上方标注具体数量。
    """
    out_dir = _ensure_outdir(base_dir)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 识别分类特征：字符串或类别数量≤10
    cat_cols = [c for c in df.columns if (df[c].dtype == 'object') or (df[c].nunique() <= 10)]
    # 排除误入的连续变量
    cat_cols = [c for c in cat_cols if not (c in df.select_dtypes(include='number').columns and df[c].nunique() > 10)]

    if not cat_cols:
        return

    nrows = len(cat_cols)
    fig, axes = plt.subplots(nrows=nrows, ncols=1, figsize=(8, 3 * nrows), squeeze=False)

    for idx, col in enumerate(cat_cols):
        ax = axes[idx, 0]
        vc = df[col].astype(str).fillna('NaN').value_counts(dropna=False).sort_index()
        categories = vc.index.tolist()
        counts = vc.values
        x_pos = np.arange(len(categories))

        # 点大小与数量相关（线性放缩）
        size_scale = 30  # 调整基准大小
        sizes = np.clip(counts / counts.max(), 0.15, 1.0) * size_scale * 20  # 防止过小

        ax.scatter(x_pos, counts, s=sizes, color='#0284c7', alpha=0.7, edgecolors='k')

        # 标注数量
        for x, y in zip(x_pos, counts):
            ax.text(x, y + max(counts) * 0.02, str(int(y)), ha='center', va='bottom', fontsize=9)

        ax.set_title(f"{_zh(col)}")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(_zh(c) if c in ZH_MAP_EXTRA else c) for c in categories], rotation=45)
        ax.set_ylabel('计数')
        ax.grid(axis='y', linestyle='--', alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "分类特征离散图_总体.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"✅ 分类特征离散图已保存：{fig_path}")


def generate_outlier_boxplots(df: pd.DataFrame, features: list, base_dir: str) -> None:
    out_dir = _ensure_outdir(base_dir)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    for col in features:
        if col not in df.columns:
            continue
        plt.figure(figsize=(5, 5))
        sns.boxplot(y=df[col].dropna(), color='#06b6d4')
        plt.title(f"{_zh(col)} 异常变量分布箱线图")
        plt.ylabel(_zh(col))
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"异常箱线图_{_zh(col)}.png"), dpi=200)
        plt.close()


def generate_outlier_histograms(df: pd.DataFrame, features: list, base_dir: str, iqr_k: float = 1.5) -> None:
    """根据 IQR 方法绘制异常值分布直方图"""
    out_dir = _ensure_outdir(base_dir)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    for col in features:
        if col not in df.columns:
            continue

        s = df[col].dropna()
        mask = _iqr_outliers(s, k=iqr_k)
        if mask.sum() == 0:
            continue

        plt.figure(figsize=(6, 4))
        sns.histplot(s[mask], bins=30, color='#ef4444', kde=True)
        plt.title(f"{_zh(col)} 异常值分布直方图 (IQR k={iqr_k})")
        plt.xlabel(_zh(col))
        plt.ylabel('频数')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"异常直方图_{_zh(col)}.png"), dpi=200)
        plt.close()


def spearman_heatmap(df: pd.DataFrame, base_dir: str) -> None:
    out_dir = _ensure_outdir(base_dir)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    numeric_df = df.select_dtypes(include='number')
    corr_mat = numeric_df.corr(method='spearman')
    # 中文索引/列名
    corr_mat = corr_mat.rename(index=ZH_MAP_EXTRA, columns=ZH_MAP_EXTRA)
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='YlOrRd', vmin=-1, vmax=1, square=True,
                linewidths=.5, cbar_kws={'shrink': .8})
    plt.title('斯皮尔曼秩相关系数热力图', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'correlation_matrix_斯皮尔曼.png'), dpi=300)
    plt.close()


def pearson_heatmap_selected(df: pd.DataFrame, features: list, base_dir: str) -> None:
    """绘制指定数值特征的皮尔逊相关系数热力图"""
    if len(features) < 2:
        return
    out_dir = _ensure_outdir(base_dir)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    sub_df = df[features].select_dtypes(include='number')
    if sub_df.shape[1] < 2:
        return
    corr_mat = sub_df.corr(method='pearson')
    corr_mat = corr_mat.rename(index=ZH_MAP_EXTRA, columns=ZH_MAP_EXTRA)

    plt.figure(figsize=(10, 6))
    sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, square=True,
                linewidths=.5, cbar_kws={'shrink': .8})
    plt.title('重要数值特征皮尔逊相关系数热力图', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'correlation_matrix_重要特征.png'), dpi=300)
    plt.close()


def _find_col(df: pd.DataFrame, base: str) -> str:
    if base in df.columns:
        return base
    cand = [base + s for s in ['_scaled', '_std', '_standardized', '_norm', '_normalized']]
    for c in cand:
        if c in df.columns:
            return c
    return base


def plot_processed_outlier_distributions(orig_df: pd.DataFrame, cleaned_df: pd.DataFrame,
                                        feature: str, base_dir: str, iqr_k: float = 1.5) -> None:
    out_dir = _ensure_outdir(base_dir)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    col_clean = _find_col(cleaned_df, feature)
    if col_clean not in cleaned_df.columns:
        return
    s = cleaned_df[col_clean].dropna()
    mask = _iqr_outliers(s, k=iqr_k)
    plt.figure(figsize=(6, 4))
    sns.histplot(s, bins=40, color='#93c5fd', label='全部数据', stat='count')
    if mask.sum() > 0:
        sns.histplot(s[mask], bins=40, color='#ef4444', label='判定异常', alpha=0.7)
    plt.legend()
    plt.title(f"{_zh(feature)}（处理后）异常值分布")
    plt.xlabel(_zh(feature))
    plt.ylabel('频数')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"处理后异常分布_{_zh(feature)}.png"), dpi=200)
    plt.close()


def compare_distributions_before_after(orig_df: pd.DataFrame, cleaned_df: pd.DataFrame,
                                       features: list, base_dir: str) -> None:
    out_dir = _ensure_outdir(base_dir)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    for feat in features:
        col_orig = _find_col(orig_df, feat)
        col_clean = _find_col(cleaned_df, feat)
        if (col_orig not in orig_df.columns) or (col_clean not in cleaned_df.columns):
            continue
        s1 = orig_df[col_orig].dropna()
        s2 = cleaned_df[col_clean].dropna()
        plt.figure(figsize=(7, 4))
        sns.histplot(s1, bins=40, color='#60a5fa', label='转换前', stat='density', alpha=0.55)
        sns.histplot(s2, bins=40, color='#f59e0b', label='转换后', stat='density', alpha=0.55)
        plt.legend()
        plt.title(f"数据转换前后分布对比：{_zh(feat)}")
        plt.xlabel(_zh(feat))
        plt.ylabel('密度')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"分布对比_{_zh(feat)}.png"), dpi=200)
        plt.close()

# ===== 新增：执行以上分析并输出图表 =====
try:
    cleaned_path = os.path.join(current_dir, 'outputs', '2_data_cleaned.csv')
    cleaned_df = pd.read_csv(cleaned_path) if os.path.exists(cleaned_path) else None
except Exception:
    cleaned_df = None

# 1） 数值型特征分布直方图
# 2） 特征分布分析波形图
# 3） 分类特征离散图
# 4） 异常变量分布箱线图（关注核心变量）
# _focus_feats = [c for c in ['rotational_speed', 'tool_wear', 'torque'] if c in original_features.columns]
# generate_outlier_boxplots(original_features, _focus_feats, current_dir)
# 5） 异常变量分布直方图
# generate_outlier_histograms(original_features, _focus_feats, current_dir, iqr_k=1.5)
_num_cols = original_features.select_dtypes(include='number').columns.tolist()
_cont_cols_all = [c for c in _num_cols if c != 'udi' and original_features[c].nunique() > 20]
if args.all_continuous:
    _focus_feats = _cont_cols_all
else:
    _focus_feats = [c.strip() for c in args.focus.split(',') if c.strip() in original_features.columns]
    if len(_focus_feats) == 0:
        _focus_feats = [c for c in ['rotational_speed', 'tool_wear', 'torque'] if c in original_features.columns]

# 1） 数值型特征分布直方图
generate_numeric_histograms(original_features, current_dir)
# 2） 特征分布分析波形图
generate_waveform_plots(original_features, current_dir)
# 3） 分类特征离散图
generate_categorical_barplots(original_features, current_dir)
# 4） 异常变量分布箱线图（关注变量可配置）
generate_outlier_boxplots(original_features, _focus_feats, current_dir)
# 5） 异常变量分布直方图（IQR k 可配置）
generate_outlier_histograms(original_features, _focus_feats, current_dir, iqr_k=args.iqr_k)
 # 7） 斯皮尔曼秩相关系数热力图
spearman_heatmap(original_features, current_dir)
# 7b） 重要数值特征皮尔逊相关系数热力图
_sel_feats = ['air_temperature', 'process_temperature', 'tool_wear', 'rotational_speed', 'torque']
_sel_feats = [c for c in _sel_feats if c in original_features.columns]
pearson_heatmap_selected(original_features, _sel_feats, current_dir)
# 8） 转速（处理后）异常分布
if cleaned_df is not None:
    if 'rotational_speed' in original_features.columns:
        plot_processed_outlier_distributions(original_features, cleaned_df, 'rotational_speed', current_dir, iqr_k=args.iqr_k)
# 9） 工具磨损（处理后）异常分布
if cleaned_df is not None:
    if 'tool_wear' in original_features.columns:
        plot_processed_outlier_distributions(original_features, cleaned_df, 'tool_wear', current_dir, iqr_k=args.iqr_k)
# 10） 数据转换前后分布对比
if cleaned_df is not None:
    compare_distributions_before_after(original_features, cleaned_df, _focus_feats, current_dir)

print("\n✅ 已根据需求生成直方图、波形图、分类离散图、异常箱线图/直方图、斯皮尔曼热力图、处理后异常分布与前后对比图。图像位于 outputs 目录。")

# ------------- 生成 keep_features.txt -------------
numeric_df = original_features.select_dtypes(include='number')
corr_mat = numeric_df.corr()

# 1. 计算与标签的相关系数绝对值
label_col = 'machine_failure'  # 使用英文列名
label_corr = corr_mat[label_col].abs()
 
# 2. 剔除冗余：|r| ≥ 0.9 且与标签相关性较低的一方
threshold_r = args.label_corr_th       # 与标签最低相关（可配）
redundant_r = args.redundant_th        # 特征间冗余阈值（可配）
 
kept = []
for feat in label_corr.index:
    if feat == 'machine_failure':
        continue
    # 与标签相关度不足直接丢弃
    if label_corr[feat] < threshold_r:
        continue
     # 检查是否与已保留特征冗余
    is_redundant = False
    for kept_feat in kept:
        if abs(corr_mat.loc[feat, kept_feat]) >= redundant_r:
            is_redundant = True
            break
    if not is_redundant:
        kept.append(feat)
 
 # 3. 写文件
with open(os.path.join(current_dir, 'outputs', 'keep_features.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(kept))

print(f"\n✅ 通过阈值(|r|≥{threshold_r} & 非冗余阈值|r|<{redundant_r})的特征已写入 keep_features.txt")
print("保留特征：", kept)

# ----- 新增：打印正负相关性排行前五 -----
try:
    signed_corr_all = corr_mat['machine_failure'].drop('machine_failure')
    # 排除故障类特征
    fault_cols = ['twf', 'hdf', 'pwf', 'osf', 'rnf']
    signed_corr_all = signed_corr_all.drop(labels=[c for c in fault_cols if c in signed_corr_all.index], errors='ignore')
    
    # 仅保留满足阈值的特征
    signed_corr = signed_corr_all[ signed_corr_all.abs() >= threshold_r ]
    if signed_corr.empty:
        print(f"\n⚠️ 未找到与标签相关性|r|≥{threshold_r}且非故障特征的条目！")
    else:
        pos_top = signed_corr.sort_values(ascending=False).head(5)
        neg_top = signed_corr.sort_values().head(5)

        print(f"\n📈 与标签正相关 Top-5 (|r|≥{threshold_r} & 非故障类):")
        for feat, val in pos_top.items():
            print(f"   {feat}: r={val:.3f}")

        print(f"\n📉 与标签负相关 Top-5 (|r|≥{threshold_r} & 非故障类):")
        for feat, val in neg_top.items():
            print(f"   {feat}: r={val:.3f}")
except Exception as e:
    print("相关性排行输出失败：", e)
