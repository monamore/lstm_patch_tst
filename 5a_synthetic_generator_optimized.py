"""5a_synthetic_generator_optimized.py
优化版本：在生成时间戳前重新排列数据，使其更具有时序性
- 提高相邻样本的相关性
- 降低标签变化率
- 保持原有的时间戳生成逻辑

使用示例：
python 5a_synthetic_generator_optimized.py --in outputs_baseline/train_lstm.csv --out outputs_baseline/5a_data_timestampLstm.csv --mode gl_aff --reorder_method cluster
"""

import argparse
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
import warnings
warnings.filterwarnings('ignore')


def parse_args():
    p = argparse.ArgumentParser("Generate timestamps correlated with machine_failure with temporal reordering")
    p.add_argument("--in", dest="inp", required=True, help="输入 CSV，需包含 machine_failure 列")
    p.add_argument("--out", required=True, help="输出 CSV 文件路径")
    p.add_argument("--start_time", default=None, help="起始时间 (默认当前整秒)")
    p.add_argument('--target_correlation', type=float, default=0.8, help='Target Pearson correlation for timestamp and machine_failure')
    p.add_argument('--freq_ok',   default='10T', help='基础频率 (无故障样本) e.g. "10T"')
    p.add_argument('--freq_fail', default='1T',  help='基础频率 (故障样本) e.g. "1T"')
    p.add_argument('--scale', choices=['none', 'standard', 'minmax'], default='none', help='是否对数值特征进行归一化/标准化')
    p.add_argument('--mode', choices=['corr','hazard','gl_aff'], default='gl_aff', help='时间戳生成模式')
    p.add_argument('--annual_failure_rate', type=float, default=0.03, help='年故障率 λ (每设备每年)')
    p.add_argument('--years', type=float, default=5.0, help='时间轴跨度（年）用于hazard模式')
    p.add_argument('--mttr_hours_mean', type=float, default=8.0, help='平均故障恢复时间(小时)，用于指标计算')
    p.add_argument('--sample_freq', default='10min', help='样本采样间隔（hazard模式），建议使用min单位')
    p.add_argument('--metrics_out', default=None, help='输出指标文件路径（.csv或.json）')
    p.add_argument('--target_failure_rows', type=int, default=None, help='至少采样到的故障行数，若不足则注入故障窗口')
    p.add_argument('--load_profile', choices=['A','B','C','custom'], default='A', help='负载模板：A(默认)、B、C或custom')
    
    # 新增：数据重排参数
    p.add_argument('--reorder_method', choices=['cluster', 'similarity', 'gradient', 'none'], default='cluster', 
                   help='数据重排方法：cluster(聚类)、similarity(相似度)、gradient(梯度)、none(不重排)')
    p.add_argument('--n_clusters', type=int, default=10, help='聚类数量（cluster方法）')
    p.add_argument('--window_size', type=int, default=50, help='局部排序窗口大小')
    p.add_argument('--label_smoothing', type=float, default=0.3, help='标签平滑强度 (0-1)')
    
    return p.parse_args()


def reorder_data_for_temporal_consistency(df, method='cluster', n_clusters=10, window_size=50, label_smoothing=0.3):
    """
    重新排列数据以提高时序性
    
    Args:
        df: 输入数据框
        method: 重排方法 ('cluster', 'similarity', 'gradient', 'none')
        n_clusters: 聚类数量
        window_size: 局部排序窗口大小
        label_smoothing: 标签平滑强度
    
    Returns:
        重排后的数据框和统计信息
    """
    if method == 'none':
        return df.copy(), {'method': 'none', 'correlation_improvement': 0}
    
    print(f"开始数据重排，方法: {method}")
    
    # 获取数值特征
    numeric_cols = []
    for col in df.columns:
        if col not in ['machine_failure', 'Machine failure', 'UDI', 'Product ID', 'Type', 'Time step', 'Time stamp']:
            try:
                pd.to_numeric(df[col])
                numeric_cols.append(col)
            except:
                continue
    
    if not numeric_cols:
        print("警告：未找到数值特征，跳过重排")
        return df.copy(), {'method': method, 'correlation_improvement': 0}
    
    # 标准化特征用于距离计算
    scaler = StandardScaler()
    X = scaler.fit_transform(df[numeric_cols].fillna(0))
    y = df['machine_failure'].values if 'machine_failure' in df.columns else df['Machine failure'].values
    
    # 计算原始相邻相关性
    original_correlations = []
    for i, col in enumerate(numeric_cols):
        if len(X) > 1:
            corr = np.corrcoef(X[:-1, i], X[1:, i])[0, 1]
            if not np.isnan(corr):
                original_correlations.append(corr)
    
    original_label_changes = np.sum(y[1:] != y[:-1]) / len(y) if len(y) > 1 else 0
    
    print(f"原始相邻特征相关性: {np.mean(original_correlations):.4f}")
    print(f"原始标签变化率: {original_label_changes:.4f}")
    
    # 执行重排
    if method == 'cluster':
        reordered_df = _reorder_by_clustering(df, X, y, numeric_cols, n_clusters, window_size)
    elif method == 'similarity':
        reordered_df = _reorder_by_similarity(df, X, y, numeric_cols, window_size)
    elif method == 'gradient':
        reordered_df = _reorder_by_gradient(df, X, y, numeric_cols, window_size)
    else:
        reordered_df = df.copy()
    
    # 应用标签平滑
    if label_smoothing > 0:
        reordered_df = _apply_label_smoothing(reordered_df, label_smoothing, window_size)
    
    # 计算改善后的相关性
    X_new = scaler.fit_transform(reordered_df[numeric_cols].fillna(0))
    y_new = reordered_df['machine_failure'].values if 'machine_failure' in reordered_df.columns else reordered_df['Machine failure'].values
    
    new_correlations = []
    for i, col in enumerate(numeric_cols):
        if len(X_new) > 1:
            corr = np.corrcoef(X_new[:-1, i], X_new[1:, i])[0, 1]
            if not np.isnan(corr):
                new_correlations.append(corr)
    
    new_label_changes = np.sum(y_new[1:] != y_new[:-1]) / len(y_new) if len(y_new) > 1 else 0
    
    correlation_improvement = np.mean(new_correlations) - np.mean(original_correlations)
    label_change_reduction = original_label_changes - new_label_changes
    
    print(f"重排后相邻特征相关性: {np.mean(new_correlations):.4f} (改善: +{correlation_improvement:.4f})")
    print(f"重排后标签变化率: {new_label_changes:.4f} (降低: -{label_change_reduction:.4f})")
    
    stats = {
        'method': method,
        'original_correlation': np.mean(original_correlations),
        'new_correlation': np.mean(new_correlations),
        'correlation_improvement': correlation_improvement,
        'original_label_changes': original_label_changes,
        'new_label_changes': new_label_changes,
        'label_change_reduction': label_change_reduction
    }
    
    return reordered_df, stats


def _reorder_by_clustering(df, X, y, numeric_cols, n_clusters, window_size):
    """基于聚类的重排：先聚类，再在每个簇内按相似度排序"""
    print(f"使用聚类重排，聚类数: {n_clusters}")
    
    # K-means聚类
    kmeans = KMeans(n_clusters=min(n_clusters, len(X)), random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)
    
    reordered_indices = []
    
    # 按故障率对簇排序
    cluster_failure_rates = []
    for c in range(n_clusters):
        mask = clusters == c
        if np.sum(mask) > 0:
            failure_rate = np.mean(y[mask])
            cluster_failure_rates.append((c, failure_rate, np.sum(mask)))
    
    cluster_failure_rates.sort(key=lambda x: x[1])  # 按故障率排序
    
    # 在每个簇内按相似度排序
    for cluster_id, _, count in cluster_failure_rates:
        cluster_mask = clusters == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        
        if len(cluster_indices) <= 1:
            reordered_indices.extend(cluster_indices)
            continue
        
        # 在簇内使用最近邻排序
        cluster_X = X[cluster_indices]
        distances = euclidean_distances(cluster_X)
        
        # 贪心最近邻路径
        visited = set()
        current = 0
        path = [cluster_indices[current]]
        visited.add(current)
        
        while len(visited) < len(cluster_indices):
            unvisited = [i for i in range(len(cluster_indices)) if i not in visited]
            if not unvisited:
                break
            
            # 找到最近的未访问点
            nearest = min(unvisited, key=lambda i: distances[current, i])
            path.append(cluster_indices[nearest])
            visited.add(nearest)
            current = nearest
        
        reordered_indices.extend(path)
    
    return df.iloc[reordered_indices].reset_index(drop=True)


def _reorder_by_similarity(df, X, y, numeric_cols, window_size):
    """基于相似度的重排：使用最近邻链"""
    print("使用相似度重排")
    
    distances = euclidean_distances(X)
    n = len(X)
    
    # 贪心最近邻路径
    visited = set()
    current = 0
    path = [current]
    visited.add(current)
    
    while len(visited) < n:
        unvisited = [i for i in range(n) if i not in visited]
        if not unvisited:
            break
        
        # 找到最近的未访问点
        nearest = min(unvisited, key=lambda i: distances[current, i])
        path.append(nearest)
        visited.add(nearest)
        current = nearest
    
    return df.iloc[path].reset_index(drop=True)


def _reorder_by_gradient(df, X, y, numeric_cols, window_size):
    """基于梯度的重排：按主要特征的梯度排序"""
    print("使用梯度重排")
    
    # 计算每个特征与标签的相关性，选择最重要的特征
    correlations = []
    for i, col in enumerate(numeric_cols):
        corr = np.corrcoef(X[:, i], y)[0, 1]
        if not np.isnan(corr):
            correlations.append((i, abs(corr), col))
    
    if not correlations:
        return df.copy()
    
    # 按最重要的特征排序
    correlations.sort(key=lambda x: x[1], reverse=True)
    primary_feature_idx = correlations[0][0]
    
    print(f"主要排序特征: {correlations[0][2]} (相关性: {correlations[0][1]:.4f})")
    
    # 按主要特征值排序
    sort_indices = np.argsort(X[:, primary_feature_idx])
    
    return df.iloc[sort_indices].reset_index(drop=True)


def _apply_label_smoothing(df, smoothing_strength, window_size):
    """应用标签平滑以减少突变"""
    print(f"应用标签平滑，强度: {smoothing_strength}")
    
    df_smooth = df.copy()
    label_col = 'machine_failure' if 'machine_failure' in df.columns else 'Machine failure'
    y = df_smooth[label_col].values.copy()
    
    # 滑动窗口平滑
    half_window = window_size // 2
    for i in range(len(y)):
        start = max(0, i - half_window)
        end = min(len(y), i + half_window + 1)
        window_mean = np.mean(y[start:end])
        
        # 加权平均：原值 + 窗口均值
        y[i] = (1 - smoothing_strength) * y[i] + smoothing_strength * window_mean
    
    # 二值化
    df_smooth[label_col] = (y > 0.5).astype(int)
    
    return df_smooth


def main():
    args = parse_args()

    # 读取数据
    df_original = pd.read_csv(args.inp)
    
    # 标准化列名
    if 'Machine failure' in df_original.columns:
        df_original.rename(columns={'Machine failure': 'machine_failure'}, inplace=True)
    elif 'machine_failure' not in df_original.columns:
        raise ValueError("输入文件缺少 machine_failure 列")

    # 确保machine_failure是整数0/1
    df_original['machine_failure'] = pd.to_numeric(df_original['machine_failure'], errors='coerce').fillna(0).astype(int)

    # 移除可能的标题行
    try:
        if 'UDI' in df_original.columns:
            first_udi = str(df_original.iloc[0]['UDI']).strip().lower()
            if first_udi == 'udi':
                df_original = df_original.iloc[1:].reset_index(drop=True)
    except Exception:
        pass

    # 数据重排以提高时序性
    df_reordered, reorder_stats = reorder_data_for_temporal_consistency(
        df_original, 
        method=args.reorder_method,
        n_clusters=args.n_clusters,
        window_size=args.window_size,
        label_smoothing=args.label_smoothing
    )

    # 使用重排后的数据进行时间戳生成
    if args.mode in ['hazard','gl_aff']:
        # 根据负载模板覆盖参数
        annual_rate = args.annual_failure_rate
        years = args.years
        mttr = args.mttr_hours_mean
        sample_freq = args.sample_freq
        target_rows = args.target_failure_rows
        
        if args.load_profile == 'A':
            annual_rate = 0.5
            years = 0.19
            mttr = 8
            sample_freq = '10min'
            target_rows = 39 if target_rows is None else target_rows
        elif args.load_profile == 'B':
            annual_rate = 1.5
            years = 0.19
            mttr = 8
            sample_freq = '10min'
            target_rows = 39 if target_rows is None else target_rows
        elif args.load_profile == 'C':
            annual_rate = 1.34
            years = 0.19
            mttr = 10
            sample_freq = '10min'
            target_rows = 39 if target_rows is None else target_rows

        df, metrics = _generate_timestamps_hazard(
            df_reordered,
            start_time_str=args.start_time,
            sample_freq=sample_freq,
            annual_rate=annual_rate,
            years=years,
            mttr_hours_mean=mttr,
            apply_gl_aff=(args.mode=='gl_aff'),
            target_failure_rows=target_rows
        )
        
        correlation = np.corrcoef(pd.to_datetime(df["timestamp"]).astype("int64") // 10**9, df["machine_failure"])[0,1]
        print(f"[{args.mode}/{args.load_profile}] Pearson r(timestamp, machine_failure) = {correlation:.4f}")
        
        # 合并重排统计到指标中
        if metrics:
            metrics.update(reorder_stats)
    else:
        # 原corr逻辑（使用重排后的数据）
        correlation = 0.0
        attempts = 0
        max_attempts = 100
        current_freq_ok = pd.to_timedelta(args.freq_ok)
        current_freq_fail = pd.to_timedelta(args.freq_fail)
        
        while correlation < args.target_correlation and attempts < max_attempts:
            attempts += 1
            df = df_reordered.copy()
            failure_counts = df['machine_failure'].value_counts()
            print(f"Machine Failure Counts (0: {failure_counts.get(0, 0)}, 1: {failure_counts.get(1, 0)})")
            
            base_time = pd.to_datetime(args.start_time) if args.start_time else pd.Timestamp.now().floor("s")
            np.random.seed(attempts)
            
            feature_weights = {
                "Air temperature [K]": 0.1,
                "Process temperature [K]": 0.1,
                "Rotational speed [rpm]": 0.2,
                "Torque [Nm]": 0.2,
                "Tool wear [min]": 0.2
            }
            
            for feature in feature_weights.keys():
                if feature in df.columns:
                    df[feature] = pd.to_numeric(df[feature], errors='coerce').fillna(0)
            
            timestamps = []
            for _, row in df.iterrows():
                feature_contribution = sum((row[f] / max(df[f].max(), 1e-6)) * w 
                                         for f, w in feature_weights.items() if f in df.columns)
                
                if row["machine_failure"] == 1:
                    offset_seconds = current_freq_fail.total_seconds() + (feature_contribution * current_freq_fail.total_seconds() * 0.5)
                else:
                    offset_seconds = current_freq_ok.total_seconds() + (feature_contribution * current_freq_ok.total_seconds() * 0.5)
                
                offset_seconds += np.random.rand() * 10
                timestamps.append(base_time + pd.to_timedelta(offset_seconds, unit='s'))
            
            df["timestamp"] = timestamps
            df['time_step'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds()
            
            ts_seconds = pd.to_datetime(df["timestamp"]).astype("int64") // 10**9
            correlation = np.corrcoef(ts_seconds, df["machine_failure"])[0, 1]
            print(f"Attempt {attempts}: Pearson correlation(timestamp, machine_failure) = {correlation:.4f}")
            
            if abs(correlation) < args.target_correlation:
                print(f"Correlation {correlation:.4f} is below target {args.target_correlation}. Regenerating timestamps...")
                min_freq_seconds = 1.0
                max_freq_seconds = 86400.0
                correlation_gap = args.target_correlation - correlation
                adjustment_factor = 1 + (abs(correlation_gap) * (1.0 if correlation < 0 else 0.5))
                current_freq_fail = pd.to_timedelta(min(current_freq_fail.total_seconds() * (1 + adjustment_factor * 0.2), max_freq_seconds), unit='s')
                current_freq_ok = pd.to_timedelta(max(current_freq_ok.total_seconds() * (1 - adjustment_factor * 0.2), min_freq_seconds), unit='s')
                
                if current_freq_ok >= current_freq_fail * 0.5:
                    current_freq_ok = pd.to_timedelta(max(current_freq_fail.total_seconds() * 0.1, min_freq_seconds), unit='s')
                    current_freq_fail = pd.to_timedelta(min(current_freq_ok.total_seconds() * 2.0, max_freq_seconds), unit='s')
                
                if current_freq_ok >= current_freq_fail:
                    current_freq_fail = pd.to_timedelta(current_freq_ok.total_seconds() + min_freq_seconds, unit='s')
        
        metrics = reorder_stats

    # 输出列统一处理
    lower_to_canonical = {
        'udi': 'UDI',
        'air_temperature': 'Air temperature [K]',
        'process_temperature': 'Process temperature [K]',
        'rotational_speed': 'Rotational speed [rpm]',
        'torque': 'Torque [Nm]',
        'tool_wear': 'Tool wear [min]',
        'twf': 'TWF',
        'hdf': 'HDF',
        'pwf': 'PWF',
        'osf': 'OSF',
        'rnf': 'RNF',
    }
    
    for src, dst in lower_to_canonical.items():
        if src in df.columns and dst not in df.columns:
            df.rename(columns={src: dst}, inplace=True)

    # 填充缺失列
    if 'Product ID' not in df.columns:
        df['Product ID'] = 'P-000'
    if 'Type' not in df.columns:
        df['Type'] = 'L'
    if 'UDI' not in df.columns:
        df['UDI'] = np.arange(1, len(df) + 1)
    
    for cause in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']:
        if cause not in df.columns:
            df[cause] = 0

    # 重命名列
    df.rename(columns={
        "time_step": "Time step",
        "timestamp": "Time stamp",
        "machine_failure": "Machine failure"
    }, inplace=True)
    
    # 选择输出列
    desired_cols = [
        "Time step", "Time stamp", "UDI", "Product ID", "Type", "Air temperature [K]",
        "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]",
        "Tool wear [min]", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"
    ]
    output_column_names = [c for c in desired_cols if c in df.columns]
    df = df[output_column_names]

    # 移除意外的标题行
    try:
        if isinstance(df.iloc[0]['UDI'], str) and df.iloc[0]['UDI'].strip().lower() == 'udi':
            df = df.iloc[1:].reset_index(drop=True)
    except Exception:
        pass

    # 可选归一化/标准化
    if args.scale != 'none':
        scaler_cls = StandardScaler if args.scale == 'standard' else MinMaxScaler
        scaler = scaler_cls()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['Time step', 'Machine failure']
        scale_cols = [c for c in numeric_cols if c not in exclude_cols]
        df_scaled = df.copy()
        df_scaled[scale_cols] = scaler.fit_transform(df_scaled[scale_cols])
        scaled_out = args.out.replace('.csv', f'_{args.scale}.csv')
        df_scaled.to_csv(scaled_out, index=False, header=True)
        print(f"Scaled file saved -> {scaled_out}")

    # 保存主输出
    df.to_csv(args.out, index=False, header=True)
    print(f"File saved -> {args.out}")

    # 保存指标输出
    if args.metrics_out and metrics is not None:
        if args.metrics_out.lower().endswith('.json'):
            import json
            with open(args.metrics_out, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
        else:
            pd.DataFrame([metrics]).to_csv(args.metrics_out, index=False)
        print(f"Metrics saved -> {args.metrics_out}")


def _compute_failure_metrics(annual_rate: float, years: float, mttr_hours_mean: float, n_fail_sim: int):
    """计算平均故障间隔时间(MTBF)、平均恢复时间(MTTR)、平均无故障时间(MTNTF)"""
    mtbf_years = (1.0 / annual_rate) if annual_rate > 0 else float('inf')
    expected_failures = annual_rate * years
    n_fail = n_fail_sim
    mttr_days = mttr_hours_mean / 24.0
    mtbf_days = mtbf_years * 365.0
    mtntf_days = max(mtbf_days - mttr_days, 0.0)
    
    return {
        'annual_rate': annual_rate,
        'span_years': years,
        'expected_failures': expected_failures,
        'simulated_failures': n_fail,
        'MTBF_days': mtbf_days,
        'MTTR_days': mttr_days,
        'MTNTF_days': mtntf_days
    }


def _generate_timestamps_hazard(df: pd.DataFrame, start_time_str: str, sample_freq: str,
                                annual_rate: float, years: float, mttr_hours_mean: float,
                                apply_gl_aff: bool=False, target_failure_rows: int|None=None):
    """生成基于危险率的时间戳"""
    base_time = pd.to_datetime(start_time_str) if start_time_str else pd.Timestamp.now().floor('s')
    freq_td = pd.to_timedelta(sample_freq)
    step_seconds = int(max(freq_td.total_seconds(), 1))
    n_rows = len(df)
    timestamps_axis = [base_time + i * freq_td for i in range(n_rows)]

    # 模拟故障到达：泊松过程
    np.random.seed(42)
    n_fail_sim = np.random.poisson(annual_rate * years)
    fail_indices = []
    
    if n_fail_sim > 0:
        inter_arrival_years = np.random.exponential(scale=(1.0 / max(annual_rate,1e-9)), size=n_fail_sim)
        arrival_years = np.clip(np.cumsum(inter_arrival_years), 0, years - 1e-6)
        arrival_seconds = (arrival_years * 365.0 * 24 * 3600).astype(int)
        fail_indices = [min(n_rows - 1, sec // step_seconds) for sec in arrival_seconds]
        fail_indices = sorted(set(fail_indices))

    # 时间戳填充
    df = df.copy()
    df['timestamp'] = timestamps_axis
    df['time_step'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds()

    # 计算指标
    metrics = _compute_failure_metrics(annual_rate, years, mttr_hours_mean, len(fail_indices))

    # 故障窗口注入
    if target_failure_rows and target_failure_rows > 0:
        samples_per_event = max(1, int((mttr_hours_mean * 3600) / step_seconds))
        min_events_needed = max(1, int(np.ceil(target_failure_rows / samples_per_event)))
        
        if len(fail_indices) < min_events_needed:
            gap = max(1, n_rows // (min_events_needed + 1))
            extra = []
            cur = gap
            while len(extra) < (min_events_needed - len(fail_indices)) and cur < n_rows:
                extra.append(cur)
                cur += gap
            fail_indices = sorted(set(fail_indices + extra))[:min_events_needed]
        
        mf = df['machine_failure'].astype(int).values.copy()
        for idx in fail_indices:
            start = idx
            end = min(n_rows, idx + samples_per_event)
            mf[start:end] = 1
        df['machine_failure'] = mf
        metrics['simulated_failures'] = len(fail_indices)

    # GLAFF处理
    if apply_gl_aff:
        ts = df['time_step'].values.astype(float)
        g_mu, g_sigma = np.mean(ts), np.std(ts) if np.std(ts) > 0 else 1.0
        ts_g = (ts - g_mu) / g_sigma
        med = np.median(ts_g)
        q1, q3 = np.percentile(ts_g, [25, 75])
        iqr = max(q3 - q1, 1e-6)
        ts_r = med + (ts_g - med) * (1.4826 * iqr)
        win = 32
        local_density = np.convolve((df['machine_failure'].values>0).astype(float), np.ones(win)/win, mode='same')
        alpha = np.clip(local_density, 0.1, 0.9)
        ts_fused = alpha * ts_r + (1 - alpha) * ts
        ts_fused = np.maximum.accumulate(ts_fused)
        df['time_step'] = ts_fused
        df['timestamp'] = df['timestamp'].min() + pd.to_timedelta(df['time_step'], unit='s')

    return df, metrics


if __name__ == "__main__":
    main()