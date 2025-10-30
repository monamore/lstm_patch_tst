"""异常值检查与判断：采用多方法联合检测策略，结合统计分布与机器学习两种思路，确保异常点被全面、准确地识别
step1. 数据相关性过滤
step2. 通过脚本参数可选择特征筛选方法“lstm”：基于机器学习模型的特征筛选方法是提升模型性能和效率的关键步骤之一。使用LSTM模型进行特征筛选，最终筛选出数据集中所有特征重要性综合得分排名靠前的5个特征作为模型训练拟合的特征子集，控制台打印出数据集特征分析结果
step3. 通过脚本参数可选择特征筛选方法“lstm_patchTST”：基于机器学习模型的特征筛选方法是提升模型性能和效率的关键步骤之一。本文除了使用LSTM模型进行特征筛选外，还特别使用PatchTST模型通过注意力机制识别关键特征。最终筛选出数据集中所有特征重要性综合得分排名靠前的5个特征作为模型训练拟合的特征子集，控制台打印出数据集特征分析结果
step4. 采取差异化处理策略，避免“一刀切”导致信息损失，具体实现要求如下：
        场景	处理策略	实施细节
        单点突变	删除 + 线性插值	若前后 3 点内恢复正常，采用线性插值修复
        连续异常段	整段剔除	连续 ≥5 个异常点视为无效工况，整段删除
        逻辑冲突	标记 + 权重下调	训练时赋予样本权重 0.1，降低其影响
step5. 打印异常值处理结果，以转速为例，格式参考如下：
        指标	原始数据	处理后	变化率
        异常点数量	287	0	xx%
        均值（rpm）	1538.8	1538.7	xx%
        标准差	179.3	165.2	xx%
        偏度	1.993	0.214	xx%
注意：step2, step3 控制台需要打印出各特征的中文名称；
"""
# 可视化主成分与原始特征关系
import seaborn as sns
import numpy as np


import pandas as pd
import os
import warnings
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import re
import argparse
from sklearn.neighbors import LocalOutlierFactor
from numpy.fft import rfft, rfftfreq
# 恢复导入 ↓↓↓
from sklearn.decomposition import PCA

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

warnings.filterwarnings('ignore')

# 新增：类别变量独热编码函数
def encode_categorical(df: pd.DataFrame):
    """对object类型或类别特征进行独热编码，避免对异常检测造成影响
    仅对列类别数小于阈值的列进行编码，防止维度爆炸
    """
    cat_cols = [c for c in df.select_dtypes(include=['object', 'category']).columns if df[c].nunique() <= 20]
    if cat_cols:
        print(f"对以下类别列进行独热编码: {cat_cols}")
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    else:
        print("未检测到需要编码的类别列")
    return df

def load_and_validate_data(input_file):
    """加载数据并进行基本验证"""
    print("开始加载数据...")
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"找不到输入文件: {input_file}")
    df = pd.read_csv(input_file)
    print(f"原始数据形状: {df.shape}")
    return df

def optimize_contamination(df, numerical_cols):
    """优化contamination参数"""
    print("开始优化contamination参数...")
    contamination_range = np.arange(0.01, 0.11, 0.01)
    scores = []
    
    for cont in contamination_range:
        iso = IsolationForest(contamination=cont, random_state=42, n_jobs=-1)
        labels = iso.fit_predict(df[numerical_cols])
        if len(np.unique(labels)) > 1:  # 确保有两个以上的类别
            score = silhouette_score(df[numerical_cols], labels)
            scores.append(score)
            print(f"Contamination: {cont:.2f}, Silhouette Score: {score:.4f}")
    
    best_contamination = contamination_range[np.argmax(scores)]
    print(f"最优contamination值: {best_contamination:.2f}")
    return best_contamination

# -------- 新增：统计法与联合策略工具函数 --------

def _zscore_outliers(df, cols, threshold=3.0):
    z = (df[cols] - df[cols].mean()) / (df[cols].std(ddof=0) + 1e-9)
    return (np.abs(z) > threshold).any(axis=1)


def _iqr_outliers(df, cols, k=1.5):
    mask = np.zeros(len(df), dtype=bool)
    for c in cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        mask |= (df[c] < lower) | (df[c] > upper)
    return mask


def _lof_outliers(df, cols, contamination, n_neighbors=20):
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    labels = lof.fit_predict(df[cols])
    return labels == -1


def _isof_outliers(df, cols, contamination):
    iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1,
                          max_samples='auto', bootstrap=True)
    labels = iso.fit_predict(df[cols])
    return labels == -1


def _combine_masks(masks, rule='majority'):
    """masks: list[np.ndarray[bool]]"""
    m = np.stack(masks, axis=1)  # [N, K]
    k = m.shape[1]
    votes = m.sum(axis=1)
    if rule == 'any':
        return votes >= 1
    if rule == 'all':
        return votes == k
    # default majority
    return votes >= int(np.ceil(k / 2))


def _find_segments(mask: np.ndarray):
    """将布尔掩码划分为连续段，返回[(start, end)]，闭区间"""
    segs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs


def _linear_interpolate_rows(df, cols, idx_list):
    df_interp = df.copy()
    for c in cols:
        # 仅将这些索引置为NaN，再整体线性插值
        df_interp.loc[idx_list, c] = np.nan
        df_interp[c] = df_interp[c].interpolate(method='linear', limit_direction='both')
    return df_interp


def _detect_logic_conflicts(df):
    """简单规则示例：转速为0但扭矩>50；温度>400K"""
    rules = []
    if all(col in df.columns for col in ['rotational_speed', 'torque']):
        rules.append((df['rotational_speed'] <= 0) & (df['torque'] > 50))
    if 'air_temperature' in df.columns:
        rules.append(df['air_temperature'] > 400)
    if 'process_temperature' in df.columns:
        rules.append(df['process_temperature'] > 450)
    if not rules:
        return np.zeros(len(df), dtype=bool)
    mask = rules[0]
    for r in rules[1:]:
        mask |= r
    return mask.values if hasattr(mask, 'values') else mask

def remove_outliers(
    df,
    z_thresh=3.0,
    iqr_k=1.5,
    lof_k=20,
    segment_min_len=5,
    single_point_window=3,
    vote_rule='majority',
    contamination=None,
):
    """多方法联合检测 + 差异化处理（参数化）
    - 统计法：Z-score、IQR
    - 机器学习：LOF、IsolationForest（可自动/固定 contamination）
    - 差异化处理：
        * 单点突变（连续段长度==1）-> 删除该点并对数值列线性插值；仅当“前后N点内均为正常”才插值，否则删除
        * 连续异常段（长度>=segment_min_len）-> 整段删除
        * 逻辑冲突 -> 不删除，标记 sample_weight=0.1
    返回：清洗后的 DataFrame
    """
    print("开始异常值检测...")
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # 逻辑冲突检测（先做标记，不删除）
    logic_conflict_mask = _detect_logic_conflicts(df)
    df_out = df.copy()
    df_out['sample_weight'] = 1.0
    df_out.loc[logic_conflict_mask, 'sample_weight'] = 0.1
    df_out['logic_conflict_flag'] = logic_conflict_mask.astype(int)

    # contamination：若未指定则自动优化
    if contamination is None:
        best_contamination = optimize_contamination(df_out, numerical_cols)
    else:
        best_contamination = float(contamination)
        print(f"使用固定 contamination: {best_contamination:.2f}")

    # 各方法掩码（使用参数化阈值/邻居数/投票规则）
    mask_z   = _zscore_outliers(df_out, numerical_cols, threshold=z_thresh)
    mask_iqr = _iqr_outliers(df_out, numerical_cols, k=iqr_k)
    mask_lof = _lof_outliers(df_out, numerical_cols, contamination=best_contamination, n_neighbors=lof_k)
    mask_iso = _isof_outliers(df_out, numerical_cols, contamination=best_contamination)

    combined_mask = _combine_masks([mask_z, mask_iqr, mask_lof, mask_iso], rule=vote_rule)

    # 记录检测标签用于可视化（处理前）
    labels = np.where(combined_mask, -1, 1)
    plot_anomaly_detection(df_out[numerical_cols], labels)

    # 差异化处理：基于连续段
    segs = _find_segments(combined_mask)
    to_drop_segments = [(s, e) for (s, e) in segs if (e - s + 1) >= segment_min_len]

    # 单点：根据“前后N点内恢复正常”决定插值或删除
    n = len(combined_mask)
    single_interp_idx = []
    single_drop_idx = []
    for (s, e) in segs:
        if (e - s + 1) == 1:
            i = s
            left_range = range(max(0, i - single_point_window), i)
            right_range = range(i + 1, min(n, i + 1 + single_point_window))
            left_ok = all(not combined_mask[j] for j in left_range) and (i - max(0, i - single_point_window) >= 1)
            right_ok = all(not combined_mask[j] for j in right_range) and (min(n, i + 1 + single_point_window) - (i + 1) >= 1)
            if left_ok and right_ok:
                single_interp_idx.append(i)
            else:
                single_drop_idx.append(i)

    print(
        f"检测到异常段数量: {len(segs)} (单点共{len(single_interp_idx)+len(single_drop_idx)}，其中插值{len(single_interp_idx)}，删除{len(single_drop_idx)}；连续≥{segment_min_len}: {len(to_drop_segments)})"
    )

    # 1) 删除：连续段 + 不满足条件的单点
    to_drop_idx = []
    for s, e in to_drop_segments:
        to_drop_idx.extend(list(range(s, e + 1)))
    to_drop_idx.extend(single_drop_idx)
    if to_drop_idx:
        df_out = df_out.drop(index=to_drop_idx)

    # 2) 对满足条件的单点 -> 线性插值修复（仅数值列）
    if single_interp_idx:
        df_out = _linear_interpolate_rows(df_out, numerical_cols, single_interp_idx)

    # 处理后重新检测一次用于对比统计
    mask_z_after   = _zscore_outliers(df_out, numerical_cols, threshold=z_thresh)
    mask_iqr_after = _iqr_outliers(df_out, numerical_cols, k=iqr_k)
    mask_lof_after = _lof_outliers(df_out, numerical_cols, contamination=best_contamination, n_neighbors=lof_k)
    mask_iso_after = _isof_outliers(df_out, numerical_cols, contamination=best_contamination)
    combined_mask_after = _combine_masks([mask_z_after, mask_iqr_after, mask_lof_after, mask_iso_after], rule=vote_rule)

    # 统计信息打印（以转速为例）
    if 'rotational_speed' in df.columns:
        before = {
            '异常点数量': int(combined_mask.sum()),
            '均值': float(df['rotational_speed'].mean()),
            '标准差': float(df['rotational_speed'].std(ddof=0)),
            '偏度': float(df['rotational_speed'].skew())
        }
        after_series = df_out['rotational_speed']
        after = {
            '异常点数量': int(combined_mask_after.sum()),
            '均值': float(after_series.mean()),
            '标准差': float(after_series.std(ddof=0)),
            '偏度': float(after_series.skew())
        }
        def ratio(a, b):
            return f"{((a - b) / (a + 1e-9) * 100):.2f}%"
        print("\n转速（Rotational speed）异常值处理结果：")
        print("指标\t原始数据\t处理后\t变化率")
        print(f"异常点数量\t{before['异常点数量']}\t{after['异常点数量']}\t{ratio(before['异常点数量'], after['异常点数量'])}")
        print(f"均值（rpm）\t{before['均值']:.1f}\t{after['均值']:.1f}\t{ratio(before['均值'], after['均值'])}")
        print(f"标准差\t{before['标准差']:.1f}\t{after['标准差']:.1f}\t{ratio(before['标准差'], after['标准差'])}")
        print(f"偏度\t{before['偏度']:.3f}\t{after['偏度']:.3f}\t{ratio(before['偏度'], after['偏度'])}")

    # 统计信息打印（所有数值列）
    stats_rows = []
    for col in numerical_cols:
        before_series = df[col]
        after_series = df_out[col]
        if col == 'rotational_speed':
            before_anoms = int(combined_mask.sum())
            after_anoms = int(combined_mask_after.sum())
        else:
            before_anoms = int((_zscore_outliers(df[[col]], [col], threshold=z_thresh) | _iqr_outliers(df[[col]], [col], k=iqr_k)).sum())
            after_anoms = int((_zscore_outliers(df_out[[col]], [col], threshold=z_thresh) | _iqr_outliers(df_out[[col]], [col], k=iqr_k)).sum())
        stats_rows.append({
            '特征': col,
            '异常点数量_前': before_anoms,
            '异常点数量_后': after_anoms,
            '均值_前': float(before_series.mean()),
            '均值_后': float(after_series.mean()),
            '标准差_前': float(before_series.std(ddof=0)),
            '标准差_后': float(after_series.std(ddof=0)),
            '偏度_前': float(before_series.skew()),
            '偏度_后': float(after_series.skew())
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs', 'anomaly_processing_stats.csv')
    stats_df.to_csv(stats_out_path, index=False, encoding='utf-8-sig')
    print(f'✅ 各特征异常值处理统计已保存至 {stats_out_path}')

    print(f"\n异常值清除前数据形状: {df.shape}")
    print(f"异常值清除后数据形状: {df_out.shape}")
    print(f"清除/修复的异常点数量: {len(df) - len(df_out) + len(single_interp_idx)}")
    print(f"异常值比例(删除): {(len(df) - len(df_out)) / len(df) * 100:.2f}%  | 插值修复: {len(single_interp_idx)} 点")

    return df_out.reset_index(drop=True)

def plot_anomaly_detection(X, labels):
    """使用 PCA(2 维) 投影后的异常检测可视化"""
    plt.figure(figsize=(15, 5))
    # 重新启用 PCA 投影
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    # 散点图
    plt.subplot(121)
    plt.scatter(X_pca[labels == 1, 0], X_pca[labels == 1, 1],
                c='blue', label='正常样本', alpha=0.5)
    plt.scatter(X_pca[labels == -1, 0], X_pca[labels == -1, 1],
                c='red', label='异常样本', alpha=0.7)
    plt.title('异常检测结果 (PCA 投影)')
    plt.legend()

    # 直方图
    plt.subplot(122)
    plt.hist(labels, bins=2, rwidth=0.8)
    plt.title('异常值分布')
    plt.xticks([-1, 1], ['异常样本', '正常样本'])
    # 保存
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'outputs', 'anomaly_detection_results.png'), dpi=300)
    plt.close()

def feature_scaling(df):
    """使用RobustScaler进行特征缩放"""
    print("开始特征缩放...")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    scaler = RobustScaler()
    df_scaled = df.copy()
    df_scaled[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    return df_scaled

def feature_engineering(df):
    """优化的特征工程：基于领域知识的智能特征构造"""
    print("开始优化特征工程...")
    df_new = df.copy()
    
    # 核心物理特征（基于设备工作原理）
    print("构造核心物理特征...")
    
    # 1. 功率相关特征（关键故障指标）
    if all(col in df_new.columns for col in ['rotational_speed', 'torque']):
        df_new['power'] = df_new['rotational_speed'] * df_new['torque'] / 9550  # 功率(kW)
        df_new['power_density'] = df_new['power'] / (df_new['tool_wear'] + 1)  # 功率密度
        df_new['torque_speed_ratio'] = df_new['torque'] / (df_new['rotational_speed'] + 1)
    
    # 2. 温度相关特征（热故障检测）
    if all(col in df_new.columns for col in ['air_temperature', 'process_temperature']):
        df_new['temp_diff'] = df_new['process_temperature'] - df_new['air_temperature']
        df_new['temp_ratio'] = df_new['process_temperature'] / (df_new['air_temperature'] + 273.15)
        df_new['thermal_stress'] = df_new['temp_diff'] * df_new['power'] if 'power' in df_new.columns else df_new['temp_diff']
    
    # 3. 工具磨损相关特征
    if 'tool_wear' in df_new.columns:
        df_new['wear_rate'] = df_new['tool_wear'].diff().fillna(0).clip(lower=0)  # 磨损速率
        df_new['wear_power_interaction'] = df_new['tool_wear'] * df_new.get('power', 1)
    
    # 4. 关键趋势特征（仅选择最重要的）
    critical_cols = ['power', 'temp_diff', 'tool_wear'] if 'power' in df_new.columns else ['temp_diff', 'tool_wear']
    for col in critical_cols:
        if col in df_new.columns:
            # 短期趋势（3点窗口）
            df_new[f'{col}_trend3'] = df_new[col].rolling(window=3).apply(
                lambda x: (x.iloc[-1] - x.iloc[0]) / 3 if len(x) == 3 else 0, raw=False
            ).fillna(0)
            
            # 变异系数（稳定性指标）
            df_new[f'{col}_cv3'] = (df_new[col].rolling(window=3).std() / 
                                   (df_new[col].rolling(window=3).mean() + 1e-8)).fillna(0)
    
    # 5. 异常检测特征（基于统计控制）
    for col in ['rotational_speed', 'torque', 'temp_diff']:
        if col in df_new.columns:
            # 3-sigma异常标记
            mean_val = df_new[col].mean()
            std_val = df_new[col].std()
            df_new[f'{col}_anomaly'] = ((df_new[col] - mean_val).abs() > 3 * std_val).astype(int)
    
    # 6. 特征质量控制：移除低质量特征
    print("执行特征质量控制...")
    
    # 移除常数特征
    constant_cols = []
    for col in df_new.columns:
        if df_new[col].nunique() <= 1:
            constant_cols.append(col)
    
    if constant_cols:
        df_new = df_new.drop(columns=constant_cols)
        print(f"移除常数特征: {constant_cols}")
    
    # 移除高度相关的冗余特征（相关系数>0.95）
    numeric_cols = df_new.select_dtypes(include=[np.number]).columns
    corr_matrix = df_new[numeric_cols].corr().abs()
    
    # 找到高相关特征对
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if corr_matrix.iloc[i, j] > 0.95:
                high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
    
    # 移除冗余特征（保留原始特征，移除派生特征）
    original_features = ['air_temperature', 'process_temperature', 'rotational_speed', 'torque', 'tool_wear']
    to_remove = []
    for feat1, feat2 in high_corr_pairs:
        if feat1 in original_features and feat2 not in original_features:
            to_remove.append(feat2)
        elif feat2 in original_features and feat1 not in original_features:
            to_remove.append(feat1)
        elif feat1 not in original_features and feat2 not in original_features:
            # 都是派生特征，移除名字较长的（通常是更复杂的）
            to_remove.append(feat1 if len(feat1) > len(feat2) else feat2)
    
    to_remove = list(set(to_remove))
    if to_remove:
        df_new = df_new.drop(columns=to_remove)
        print(f"移除高相关冗余特征: {to_remove}")
    
    # 填充NaN值（使用前向填充+后向填充）
    df_new = df_new.fillna(method='ffill').fillna(method='bfill')
    
    print(f"优化特征工程完成: {df.shape[1]} -> {df_new.shape[1]} 特征")
    print(f"新增特征: {[col for col in df_new.columns if col not in df.columns]}")
    
    return df_new

def dimension_reduction(df, n_components=0.95, num_components=None):
    """使用PCA进行降维，保留95%的方差"""
    print("开始降维处理...")
    numerical_cols = df.select_dtypes(include=[np.number]).columns

    # 英文-中文映射（只写基础名）
    feature_name_map = {
        'time_stamp': '检测时间',
        'product_id': '产品编号',
        'type': '类型',
        'air_temperature': '空气温度',
        'process_temperature': '工艺温度',
        'rotational_speed': '转速',
        'torque': '扭矩',
        'tool_wear': '刀具磨损',
        'temp_diff': '温差',
        'power': '功率',
        # 其它特征可继续补充
    }

    # 后缀映射
    suffix_map = {
        '_MA3': '3步均值',
        '_MA5': '5步均值'
    }

    def translate_feature(col):
        # 先匹配后缀
        for suf_en, suf_cn in suffix_map.items():
            if col.endswith(suf_en):
                base = col[:-len(suf_en)]
                base_cn = feature_name_map.get(base, base)
                return f"{base_cn}{suf_cn}"
        # 没有后缀的直接翻译
        return feature_name_map.get(col, col)

    xticklabels = [translate_feature(col) or col for col in numerical_cols]

    if num_components is not None:
        pca = PCA(n_components=min(num_components, df.shape[1]))
    else:
        pca = PCA(n_components=n_components)
    pca_result = pca.fit_transform(df[numerical_cols])
    
    # 创建新的DataFrame
    df_pca = pd.DataFrame(
        data=pca_result,
        columns=pd.Index([f'PC{i+1}' for i in range(pca_result.shape[1])])
    )
    
    print(f"PCA降维后数据形状: {df_pca.shape}")
    print(f"保留的方差比例: {sum(pca.explained_variance_ratio_):.4f}")

    # 可视化主成分贡献率
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,5))
    plt.bar(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_, alpha=0.7, label='单个主成分贡献率')
    plt.step(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_.cumsum(), where='mid', color='red', label='累计贡献率')
    plt.xlabel('主成分编号')
    plt.ylabel('方差解释率')
    plt.title('主成分贡献率与累计贡献率')
    plt.xticks(range(1, len(pca.explained_variance_ratio_)+1))
    plt.legend()
    plt.tight_layout()
    plt.savefig('pca_variance_ratio.png', dpi=300)
    plt.close()


    plt.figure(figsize=(12,6))
    sns.heatmap(
        np.abs(pca.components_),
        cmap='viridis',
        annot=False,
        yticklabels=[f'PC{i+1}' for i in range(pca.n_components_)],
        xticklabels=xticklabels
    )
    plt.title('主成分与原始特征的关系（载荷绝对值热力图）')
    plt.xlabel('原始特征')
    plt.ylabel('主成分')
    plt.tight_layout()
    plt.savefig('pca_feature_loadings.png', dpi=300)
    plt.close()

    return df_pca

def main():
    parser = argparse.ArgumentParser(description='数据清洗与特征工程脚本')
    parser.add_argument('--input', type=str, required=True, help='输入文件路径')
    parser.add_argument('--output', type=str, required=True, help='输出文件路径')
    parser.add_argument('--output_suffix', type=str, default='', help='输出文件后缀，用于区分不同实验版本')
    parser.add_argument('--z', type=float, default=3.0, help='Z-score 阈值，默认3.0')
    parser.add_argument('--iqr_k', type=float, default=1.5, help='IQR 系数，默认1.5')
    parser.add_argument('--lof_k', type=int, default=20, help='LOF 邻居数，默认20')
    parser.add_argument('--segment_min_len', type=int, default=5, help='连续异常段删除的最小长度，默认≥5')
    parser.add_argument('--single_window', type=int, default=3, help='单点插值的前后窗口大小，默认3')
    parser.add_argument('--vote_rule', type=str, default='majority', choices=['any','majority','all'], help='多方法融合规则')
    parser.add_argument('--contamination', type=float, default=None, help='固定 contamination；若不提供则自动优化')
    parser.add_argument('--enable_feature_engineering', action='store_true', help='是否启用特征工程，默认False（仅使用原始特征）')
    args = parser.parse_args()

    # 处理输入输出路径
    input_file = args.input
    output_file = args.output
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")

    print('参数设置:', vars(args))
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")

    df = load_and_validate_data(input_file)
    df = encode_categorical(df)  # 先进行类别变量编码
    
    # 根据参数决定是否启用特征工程
    if args.enable_feature_engineering or args.output_suffix == 'with_fe':
        print("✅ 启用优化特征工程")
        df_engineered = feature_engineering(df)
    else:
        print("⚠️  跳过特征工程，使用原始特征")
        df_engineered = df
        
    df_clean = remove_outliers(
        df_engineered,
        z_thresh=args.z,
        iqr_k=args.iqr_k,
        lof_k=args.lof_k,
        segment_min_len=args.segment_min_len,
        single_point_window=args.single_window,
        vote_rule=args.vote_rule,
        contamination=args.contamination,
    )
    df_scaled = feature_scaling(df_clean)

    # 保存最终数据
    df_final = df_scaled.copy()
    print(f"💾 保存清洗后的数据，共 {df_final.shape[1]} 列，{df_final.shape[0]} 行")
    
    # 检查输出文件是否存在，避免覆盖
    if os.path.exists(output_file):
        base, ext = os.path.splitext(output_file)
        counter = 1
        while os.path.exists(f"{base}_feat{counter}{ext}"):
            counter += 1
        output_file = f"{base}_feat{counter}{ext}"
        print(f"⚠️  输出文件已存在，重命名为: {output_file}")
    
    df_final.to_csv(output_file, index=False)
    print(f"✅ 数据清洗完成，结果保存至: {output_file}")
    
    # 打印特征统计信息
    print(f"\n📊 最终数据统计:")
    print(f"   - 样本数量: {df_final.shape[0]}")
    print(f"   - 特征数量: {df_final.shape[1]}")
    if 'Machine failure' in df_final.columns:
        failure_rate = df_final['Machine failure'].mean()
        print(f"   - 故障率: {failure_rate:.4f} ({failure_rate*100:.2f}%)")
    
    # 如果启用了特征工程，打印新增特征
    if args.enable_feature_engineering or args.output_suffix == 'with_fe':
        original_cols = set(df.columns)
        new_cols = [col for col in df_final.columns if col not in original_cols]
        if new_cols:
            print(f"   - 新增特征: {new_cols}")

if __name__ == "__main__":
    main()