import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import argparse

#执行命令 -new
#python 7_sliding_window.py --train_input outputs/train.csv --val_input outputs/validation.csv --test_input outputs/test.csv --output_dir outputs --window 48 --horizon 1 --no-csv
#执行命令 -old
#python .\7_sliding_window.py --input .\6_data_balanced.csv --output .\7_data_sliding --window 48 --horizon 1
#python .\7_sliding_window.py --input .\8_selected_for_train.csv --output .\8_data_sliding --window 48 --horizon 1
def load_data(file_path):
    print(f"📂 正在读取数据: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到输入文件: {file_path}")
    
    data = pd.read_csv(file_path)
    data = data.loc[:, ~data.columns.str.endswith('.1')]  # 删除重复列
    print(f"✅ 数据形状: {data.shape}")
    return data

def create_sliding_windows(data: pd.DataFrame, window_size: int = 24, horizon: int = 1, add_time_step: bool = False):
    """创建滑动窗口序列

    Parameters
    ----------
    data : DataFrame
        输入数据，需包含 Machine failure 列
    window_size : int
        窗口长度
    horizon : int
        预测步长
    add_time_step : bool
        是否在窗口内追加归一化的 time_step 特征 (0~1)
    """
    feature_cols = [c for c in data.columns if c != 'Machine failure']
    target_col = 'Machine failure'

    X, y = [], []
    features = data[feature_cols].values
    targets = data[target_col].values 

    print(f"📐 正在创建滑动窗口，window={window_size}, horizon={horizon}, add_time_step={add_time_step}")
    for i in tqdm(range(len(data) - window_size - horizon + 1)):
        x_window = features[i:i+window_size]
        if add_time_step:
            ts = (np.arange(window_size) / (window_size - 1)).reshape(-1, 1)
            x_window = np.hstack([x_window, ts])
        y_target = targets[i + window_size + horizon - 1]
        X.append(x_window)
        y.append(y_target)

    feature_names_out = feature_cols + (["time_step"] if add_time_step else [])
    return np.array(X), np.array(y), feature_names_out

def save_dataset(X, y, feature_cols, output_prefix, no_csv=False):
    out_dir = os.path.dirname(output_prefix)
    if not out_dir:                      # 空字符串 → 当前目录
        out_dir = '.'
    os.makedirs(out_dir, exist_ok=True)

    np.save(f"{output_prefix}_X.npy", X)
    np.save(f"{output_prefix}_y.npy", y)

    if not no_csv:
        X_flat = X.reshape(X.shape[0], -1)
        window = X.shape[1]
        cols = [f"{feat}_t{t}" for t in range(window) for feat in feature_cols]
        df_out = pd.DataFrame(X_flat, columns=cols)
        df_out['Machine failure'] = y
        csv_path = f"{output_prefix}.csv"
        df_out.to_csv(csv_path, index=False)
        print(f"✅ 已保存：\n- 7_{csv_path}\n- 7_{output_prefix}_X.npy\n- 7_{output_prefix}_y.npy")
    else:
        print(f"✅ 已保存：\n- 7_{output_prefix}_X.npy\n- 7_{output_prefix}_y.npy (已跳过 CSV 保存)")
    print(f"📊 数据形状: X={X.shape}, y={y.shape}")

def parse_args():
    parser = argparse.ArgumentParser(description="滑动窗口构造器（单文件输入，适用于后续特征提取）")
    parser.add_argument('--input', type=str, default='outputs/3b_after_denoise.csv', help='输入 CSV 文件路径')
    parser.add_argument('--output_prefix', type=str, default='outputs/3c_sliding', help='输出文件名前缀(不含扩展名)')
    parser.add_argument('--window', type=int, default=24, help='滑动窗口长度')
    parser.add_argument('--horizon', type=int, default=1, help='预测步长')
    parser.add_argument('--add-time-step', action='store_true', help='在窗口内追加 time_step 特征')
    parser.add_argument('--no-csv', action='store_true', help='仅保存 .npy 文件，不生成展平 CSV')
    return parser.parse_args()

def main():
    args = parse_args()

    base_output_prefix = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output_prefix)
    input_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.input)
    df = load_data(input_path)

    # === 动态识别特征列 ===
    if 'Machine failure' not in df.columns:
        raise ValueError("❌ 数据集中缺少 'Machine failure' 列")
    
    feature_cols = [c for c in df.columns if c != 'Machine failure']
    if not feature_cols:
        raise ValueError("❌ 数据集中没有可用的特征列")
    
    df = df[feature_cols + ['Machine failure']]
    X, y, feature_cols_out = create_sliding_windows(df, args.window, args.horizon, add_time_step=args.add_time_step)

    save_dataset(X, y, feature_cols_out, base_output_prefix, no_csv=args.no_csv)
    print("\n🎉 滑动窗口数据集构造完成！接下来可进行特征提取与选择。")

if __name__ == "__main__":
    main()
