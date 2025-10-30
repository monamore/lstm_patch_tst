"""1_1_synthetic_generator.py
按 machine_failure 值控制 timestamp 的时间间隔，使两者具有显式相关性，并输出相关系数。

示例：
python 1_1_synthetic_generator.py --in outputs/1_synthetic_data.csv \
                                 --out outputs/1_synthetic_corr.csv \
                                 --start_time "2023-01-01 00:00:00" \
                                 --freq_ok "10T" --freq_fail "1T"
"""

# python d:\TST\predict_0910\3b_synthetic_generator.py --mode hazard --in d:\TST\predict_0910\outputs\3_data_denoise.csv --out d:\TST\predict_0910\outputs\3c_after_timestamp.csv --metrics_out d:\TST\predict_0910\outputs\3b_failure_time_metrics.json 

"""
执行命令
【生成时间戳场景验证】
- 默认方案 A（无需显式 hazard 参数）：
  - python d:\TST\predict_0910\3b_synthetic_generator.py --mode hazard --in d:\TST\predict_0910\ai4i2020_dataset.csv --out d:\TST\predict_0910\outputs\3b_after_denoise.csv --metrics_out d:\TST\predict_0910\outputs\3b_failure_time_metrics.json
- 切换为方案 B（重载）：
  - python d:\TST\predict_0910\3b_synthetic_generator.py --mode hazard --load_profile B --in d:\TST\predict_0910\ai4i2020_dataset.csv --out d:\TST\predict_0910\outputs\3b_after_denoise.csv --metrics_out d:\TST\predict_0910\outputs\3b_failure_time_metrics.json
- 切换为方案 C（恶劣条件校正）：
  - python d:\TST\predict_0910\3b_synthetic_generator.py --mode hazard --load_profile C --in d:\TST\predict_0910\ai4i2020_dataset.csv --out d:\TST\predict_0910\outputs\3b_after_denoise.csv --metrics_out d:\TST\predict_0910\outputs\3b_failure_time_metrics.json
- 完全自定义（custom）：
  - python d:\TST\predict_0910\3b_synthetic_generator.py --mode hazard --load_profile custom --annual_failure_rate 0.67 --years 0.19 --mttr_hours_mean 10 --sample_freq 10min --target_failure_rows 60 --in d:\TST\predict_0910\ai4i2020_dataset.csv --out d:\TST\predict_0910\outputs\3b_after_denoise.csv --metrics_out d:\TST\predict_0910\outputs\3b_failure_time_metrics.json
"""
import argparse
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
"""
python 5a_synthetic_generator.py --in outputs/16a_slid_xgb.csv --out outputs/5a_data_timestampXgb.csv --mode gl_aff
python 5a_synthetic_generator.py --in outputs/4a_data_feat_selectedLstm.csv --out outputs/5a_data_timestampLstm.csv --mode gl_aff

python 5a_synthetic_generator.py --in outputs/4a_data_feat_selectedComb.csv --out outputs/5a_data_timestampComb.csv --mode gl_aff 

"""
# 
def parse_args():
    p = argparse.ArgumentParser("Generate timestamps correlated with machine_failure")
    p.add_argument("--in", dest="inp", required=True, default='outputs/4a_data_feat_selectedLstm.csv', help="输入 CSV，需包含 machine_failure 列")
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
    # 新增：负载模板（默认方案A），custom表示完全使用传入参数
    p.add_argument('--load_profile', choices=['A','B','C','custom'], default='A', help='负载模板：A(默认)、B、C或custom')
    return p.parse_args()


def main():
    args = parse_args()

    # Read CSV with header row (AI4I dataset includes header). Do not treat header as data.
    df_original = pd.read_csv(args.inp)
    # Normalize column name for machine failure
    if 'Machine failure' in df_original.columns:
        df_original.rename(columns={'Machine failure': 'machine_failure'}, inplace=True)
    elif 'machine_failure' not in df_original.columns:
        raise ValueError("输入文件缺少 machine_failure 列")

    # Ensure machine_failure is integer 0/1
    df_original['machine_failure'] = pd.to_numeric(df_original['machine_failure'], errors='coerce').fillna(0).astype(int)

    # If the first data row accidentally contains header values (e.g., 'UDI','Product ID', ...), drop it.
    try:
        if 'UDI' in df_original.columns:
            first_udi = str(df_original.iloc[0]['UDI']).strip().lower()
            if first_udi == 'udi':
                df_original = df_original.iloc[1:].reset_index(drop=True)
    except Exception:
        pass

    if args.mode in ['hazard','gl_aff']:
        # 根据负载模板覆盖参数（除custom外）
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
            df_original,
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
    else:
        # 原 corr 逻辑
        correlation = 0.0
        attempts = 0
        max_attempts = 100
        current_freq_ok = pd.to_timedelta(args.freq_ok)
        current_freq_fail = pd.to_timedelta(args.freq_fail)
        while correlation < args.target_correlation and attempts < max_attempts:
            attempts += 1
            df = df_original.copy()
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
                df[feature] = pd.to_numeric(df[feature], errors='coerce').fillna(0)
            timestamps = []
            for _, row in df.iterrows():
                feature_contribution = sum((row[f] / max(df[f].max(), 1e-6)) * w for f, w in feature_weights.items())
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
        metrics = None

    # 输出列统一（兼容简化小写列名）
    # 将简化列映射为 AI4I 规范列名（若已存在规范列则不重复改名）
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

    # 若缺少可选列则填充默认值（当前数据可能无产品ID与类型）
    if 'Product ID' not in df.columns:
        df['Product ID'] = 'P-000'
    if 'Type' not in df.columns:
        df['Type'] = 'L'
    # 若缺少设备唯一标识 UDI，则按行号生成占位（不参与建模，仅用于结构兼容）
    if 'UDI' not in df.columns:
        df['UDI'] = np.arange(1, len(df) + 1)
    # 确保故障类型列存在
    for cause in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']:
        if cause not in df.columns:
            df[cause] = 0

    df.rename(columns={
        "time_step": "Time step",
        "timestamp": "Time stamp",
        "machine_failure": "Machine failure"
    }, inplace=True)
    desired_cols = [
        "Time step", "Time stamp", "UDI", "Product ID", "Type", "Air temperature [K]",
        "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]",
        "Tool wear [min]", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"
    ]
    # 动态选择存在的列，避免 KeyError（仍保证核心列存在）
    output_column_names = [c for c in desired_cols if c in df.columns]
    df = df[output_column_names]

    # Defensive: remove accidental header-as-data row in the output if present
    try:
        if isinstance(df.iloc[0]['UDI'], str) and df.iloc[0]['UDI'].strip().lower() == 'udi':
            df = df.iloc[1:].reset_index(drop=True)
    except Exception:
        pass

    # 可选归一化 / 标准化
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

    # 保存指标输出（如需）
    if args.metrics_out and metrics is not None:
        if args.metrics_out.lower().endswith('.json'):
            import json
            with open(args.metrics_out, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
        else:
            pd.DataFrame([metrics]).to_csv(args.metrics_out, index=False)
        print(f"Metrics saved -> {args.metrics_out}")


def _compute_failure_metrics(annual_rate: float, years: float, mttr_hours_mean: float, n_fail_sim: int):
    """计算平均故障间隔时间(MTBF)、平均恢复时间(MTTR)、平均无故障时间(MTNTF)。
    - annual_rate: 年故障率 λ
    - years: 时间跨度（年）
    - mttr_hours_mean: 平均故障恢复时间 (小时)
    - n_fail_sim: 模拟期间发生的故障次数（来自泊松采样）
    返回: dict(metrics)
    """
    # MTBF ~ 1/λ (年)
    mtbf_years = (1.0 / annual_rate) if annual_rate > 0 else float('inf')
    # 模拟期内期望故障次数
    expected_failures = annual_rate * years
    # 实际故障次数（用于采样后的指标）
    n_fail = n_fail_sim
    # MTTR 直接来自参数（小时→天）
    mttr_days = mttr_hours_mean / 24.0
    # 平均无故障时间（MTNTF）：MTBF - MTTR（以年为单位→天）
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
    base_time = pd.to_datetime(start_time_str) if start_time_str else pd.Timestamp.now().floor('s')
    # 构建时间轴：years 年按 sample_freq 采样（轴长度与数据行数对齐）
    freq_td = pd.to_timedelta(sample_freq)
    step_seconds = int(max(freq_td.total_seconds(), 1))
    n_rows = len(df)
    timestamps_axis = [base_time + i * freq_td for i in range(n_rows)]

    # 模拟故障到达：泊松过程，速率 λ = annual_rate/年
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

    # 计算指标（先于注入）
    metrics = _compute_failure_metrics(annual_rate, years, mttr_hours_mean, len(fail_indices))

    # 若要求至少采样到 target_failure_rows，则根据 MTTR 计算每次故障窗口长度并注入
    if target_failure_rows and target_failure_rows > 0:
        samples_per_event = max(1, int((mttr_hours_mean * 3600) / step_seconds))
        min_events_needed = max(1, int(np.ceil(target_failure_rows / samples_per_event)))
        # 若泊松采样到达数不足，则补充事件索引
        if len(fail_indices) < min_events_needed:
            # 均匀间隔地在时间轴上插入额外事件，避免窗口重叠
            gap = max(1, n_rows // (min_events_needed + 1))
            extra = []
            cur = gap
            while len(extra) < (min_events_needed - len(fail_indices)) and cur < n_rows:
                extra.append(cur)
                cur += gap
            fail_indices = sorted(set(fail_indices + extra))[:min_events_needed]
        # 在事件索引附近注入故障窗口，将 machine_failure 置为 1
        mf = df['machine_failure'].astype(int).values.copy()
        for idx in fail_indices:
            start = idx
            end = min(n_rows, idx + samples_per_event)
            mf[start:end] = 1
        df['machine_failure'] = mf
        # 更新指标中的 simulated_failures 为注入后的事件数量
        metrics['simulated_failures'] = len(fail_indices)

    # 可选：GLAFF占位处理（对时间戳进行全局/局部融合映射）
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