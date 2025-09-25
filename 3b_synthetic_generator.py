"""1_1_synthetic_generator.py
按 machine_failure 值控制 timestamp 的时间间隔，使两者具有显式相关性，并输出相关系数。

示例：
python 1_1_synthetic_generator.py --in outputs/1_synthetic_data.csv \
                                 --out outputs/1_synthetic_corr.csv \
                                 --start_time "2023-01-01 00:00:00" \
                                 --freq_ok "10T" --freq_fail "1T"
"""
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# python 1_1_synthetic_generator.py --in ai4i2020_dataset.csv --out outputs/1_synthetic_timestamp.csv --target_correlation 0.8
def parse_args():
    p = argparse.ArgumentParser("Generate timestamps correlated with machine_failure")
    p.add_argument("--in", dest="inp", required=True, help="输入 CSV，需包含 machine_failure 列")
    p.add_argument("--out", required=True, help="输出 CSV 文件路径")
    p.add_argument("--start_time", default=None, help="起始时间 (默认当前整秒)")
    p.add_argument('--target_correlation', type=float, default=0.8, help='Target Pearson correlation for timestamp and machine_failure')
    p.add_argument('--freq_ok',   default='10T', help='基础频率 (无故障样本) e.g. "10T"')
    p.add_argument('--freq_fail', default='1T',  help='基础频率 (故障样本) e.g. "1T"')
    p.add_argument('--scale', choices=['none', 'standard', 'minmax'], default='none', help='是否对数值特征进行归一化/标准化')
    return p.parse_args()


def main():
    args = parse_args()

    # Read CSV without header, and assign column names manually
    # Based on AI4I 2020 Predictive Maintenance Dataset structure
    column_names = [
        "UDI", "Product ID", "Type", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
        "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"
    ]
    df_original = pd.read_csv(args.inp, header=None, names=column_names)
    
    # Rename 'Machine failure' to 'machine_failure' for internal consistency
    df_original.rename(columns={'Machine failure': 'machine_failure'}, inplace=True)
    
    # Ensure machine_failure is treated as numeric (0 or 1)
    # Handle potential non-numeric values by coercing errors to NaN, then filling with 0
    df_original['machine_failure'] = pd.to_numeric(df_original['machine_failure'], errors='coerce').fillna(0).astype(int)

    if "machine_failure" not in df_original.columns:
        raise ValueError("输入文件缺少 machine_failure 列")

    correlation = 0.0
    attempts = 0
    max_attempts = 100 # Limit attempts to prevent infinite loops

    # 初始时间间隔，可由参数控制
    current_freq_ok = pd.to_timedelta(args.freq_ok)
    current_freq_fail = pd.to_timedelta(args.freq_fail)

    while correlation < args.target_correlation and attempts < max_attempts: # Aim for positive correlation
        attempts += 1
        df = df_original.copy() # Work on a copy for each attempt

        # Print counts of 0 and 1 in machine_failure
        failure_counts = df['machine_failure'].value_counts()
        print(f"Machine Failure Counts (0: {failure_counts.get(0, 0)}, 1: {failure_counts.get(1, 0)})")

        # Generate timestamps based on machine_failure
        # For machine_failure == 0, timestamps are in a smaller range
        # For machine_failure == 1, timestamps are in a larger range
        # This ensures a positive correlation

        # Define base time for timestamp generation
        base_time = pd.to_datetime(args.start_time) if args.start_time else pd.Timestamp.now().floor("s")

        # Generate random offsets for timestamps
        # These offsets will be adjusted based on machine_failure
        np.random.seed(attempts) # Use attempt number as seed for reproducibility of each attempt
        random_offsets = np.random.rand(len(df)) # Random numbers between 0 and 1

        # Define weights for each feature (can be tuned)
        feature_weights = {
            "Air temperature [K]": 0.1,
            "Process temperature [K]": 0.1,
            "Rotational speed [rpm]": 0.2,
            "Torque [Nm]": 0.2,
            "Tool wear [min]": 0.2
        }

        # Ensure feature columns are numeric
        for feature in feature_weights.keys():
            df[feature] = pd.to_numeric(df[feature], errors='coerce').fillna(0)

        timestamps = []
        for index, row in df.iterrows():
            # Calculate a base offset based on feature values
            # Normalize feature values to a 0-1 range (or similar) if necessary
            # For simplicity, let's assume higher values contribute more to the offset
            feature_contribution = 0
            for feature, weight in feature_weights.items():
                # Simple linear scaling, adjust as needed
                # Assuming features are positive and larger values mean more 'wear' or 'stress'
                feature_contribution += (row[feature] / df[feature].max()) * weight

            # Adjust offset based on machine_failure
            # If machine_failure is 1, add a significant base offset
            if row["machine_failure"] == 1:
                # Use current_freq_fail as a base for failure-related timestamps
                # Add feature contribution scaled by a factor
                offset_seconds = current_freq_fail.total_seconds() + (feature_contribution * current_freq_fail.total_seconds() * 0.5)
            else:
                # Use current_freq_ok as a base for non-failure related timestamps
                # Add feature contribution scaled by a smaller factor
                offset_seconds = current_freq_ok.total_seconds() + (feature_contribution * current_freq_ok.total_seconds() * 0.5)
            
            # Add a small random component to avoid exact duplicates and spread out timestamps
            offset_seconds += np.random.rand() * 10 # Add up to 10 seconds random jitter

            timestamps.append(base_time + pd.to_timedelta(offset_seconds, unit='s'))

        df["timestamp"] = timestamps
        df["time_step"] = np.arange(len(df)) # This should be based on actual time differences for correlation
        
        # Recalculate time_step based on actual timestamp differences for accurate correlation
        df['time_step'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds()

        # 计算相关性（将 timestamp 转为 Unix epoch 秒）
        ts_seconds = pd.to_datetime(df["timestamp"]).astype("int64") // 10**9
        correlation = np.corrcoef(ts_seconds, df["machine_failure"])[0, 1]
        print(f"Attempt {attempts}: Pearson correlation(timestamp, machine_failure) = {correlation:.4f}")

        if abs(correlation) < args.target_correlation:
            print(f"Correlation {correlation:.4f} is below target {args.target_correlation}. Regenerating timestamps...")
            # Dynamic adjustment of frequencies if correlation is not met
            # Dynamic adjustment of frequencies if correlation is not met
            # Aim to make freq_fail smaller and freq_ok larger to increase positive correlation

            # Define adjustment steps
            min_freq_seconds = 1.0      # Minimum frequency of 1 second
            max_freq_seconds = 86400.0  # Maximum frequency of 1 day (24*60*60 seconds)

            # Calculate the gap to the target correlation
            correlation_gap = args.target_correlation - correlation

            # Dynamic adjustment factor based on correlation gap
            # Larger gap means more aggressive adjustment
            # If correlation is negative, make adjustment more aggressive
            if correlation < 0:
                adjustment_factor = 1 + (abs(correlation_gap) * 1.0) # More aggressive for negative correlation
            else:
                adjustment_factor = 1 + (abs(correlation_gap) * 0.5) # Less aggressive for positive correlation

            if correlation < args.target_correlation:
                # If correlation is negative or too low positive, adjust frequencies
                # Make freq_fail larger and freq_ok smaller to increase positive correlation
                current_freq_fail = pd.to_timedelta(min(current_freq_fail.total_seconds() * (1 + adjustment_factor * 0.2), max_freq_seconds), unit='s') # Increase more
                current_freq_ok = pd.to_timedelta(max(current_freq_ok.total_seconds() * (1 - adjustment_factor * 0.2), min_freq_seconds), unit='s') # Decrease more

                # Ensure freq_ok is always significantly smaller than freq_fail
                # This is crucial for positive correlation. Maintain a minimum ratio.
                if current_freq_ok >= current_freq_fail * 0.5: # If they are too close or inverted
                    current_freq_ok = pd.to_timedelta(max(current_freq_fail.total_seconds() * 0.1, min_freq_seconds), unit='s')
                    current_freq_fail = pd.to_timedelta(min(current_freq_ok.total_seconds() * 2.0, max_freq_seconds), unit='s')

                # Final check to ensure freq_ok is always less than freq_fail
                if current_freq_ok >= current_freq_fail:
                    current_freq_fail = pd.to_timedelta(current_freq_ok.total_seconds() + min_freq_seconds, unit='s')

        else:
            print(f"Target correlation {args.target_correlation} achieved in {attempts} attempts.")

    if attempts == max_attempts and abs(correlation) < args.target_correlation:
        print(f"Warning: Could not achieve target correlation {args.target_correlation} after {max_attempts} attempts. Current correlation: {correlation:.4f}")

    # Define the final output column names as requested by the user
    output_column_names = [
        "Time step", "Time stamp", "UDI", "Product ID", "Type", "Air temperature [K]",
        "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]",
        "Tool wear [min]", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"
    ]

    # Rename internal columns to match output names
    df.rename(columns={
        "time_step": "Time step",
        "timestamp": "Time stamp",
        "machine_failure": "Machine failure" # Rename back for output
    }, inplace=True)

    # Reorder columns to match the desired output order
    df = df[output_column_names]

    # ---------------- 可选归一化 / 标准化 ----------------
    if args.scale != 'none':
        scaler_cls = StandardScaler if args.scale == 'standard' else MinMaxScaler
        scaler = scaler_cls()

        # 选择需要缩放的数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['Time step', 'Machine failure']
        scale_cols = [c for c in numeric_cols if c not in exclude_cols]

        df_scaled = df.copy()
        df_scaled[scale_cols] = scaler.fit_transform(df_scaled[scale_cols])
        scaled_out = args.out.replace('.csv', f'_{args.scale}.csv')
        df_scaled.to_csv(scaled_out, index=False, header=True)
        print(f"Scaled file saved -> {scaled_out}")

    df.to_csv(args.out, index=False, header=True)
    print(f"File saved -> {args.out}")


if __name__ == "__main__":
    main()