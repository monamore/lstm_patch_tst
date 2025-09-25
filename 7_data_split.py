import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ 输入文件不存在: {path}")
    return pd.read_csv(path)


def chronological_split(df: pd.DataFrame, time_col: str, ratios=(0.7, 0.15, 0.15)):
    """按时间顺序划分数据集 (train/val/test)"""
    if time_col not in df.columns:
        print(f"⚠️ 未找到时间列 {time_col} ，改用随机划分。")
        return random_split(df, ratios=ratios)

    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(ratios[0] * n)
    val_end = int((ratios[0] + ratios[1]) * n)

    train_df = df_sorted.iloc[:train_end]
    val_df = df_sorted.iloc[train_end:val_end]
    test_df = df_sorted.iloc[val_end:]
    return train_df, val_df, test_df


def random_split(df: pd.DataFrame, ratios=(0.7, 0.15, 0.15), random_state: int = 42):
    """随机划分数据集 (train/val/test)"""
    train_ratio, val_ratio, test_ratio = ratios

    train_df, temp_df = train_test_split(
        df,
        test_size=1 - train_ratio,
        random_state=random_state,
        shuffle=True,
    )

    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=random_state,
        shuffle=True,
    )
    return train_df, val_df, test_df


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    train_path = os.path.join(out_dir, "train.csv")
    val_path = os.path.join(out_dir, "validation.csv")
    test_path = os.path.join(out_dir, "test.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("✅ 数据集已拆分并保存：")
    print(f"  训练集: {train_path} ({len(train_df)})")
    print(f"  验证集: {val_path} ({len(val_df)})")
    print(f"  测试集: {test_path} ({len(test_df)})")


def main():
    parser = argparse.ArgumentParser(description="数据集拆分脚本 (70%/15%/15%)")
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join("outputs", "6_data_feat_sel2.csv"),
        help="输入 CSV 文件路径，默认 outputs/6_data_feat_sel2.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="输出目录，默认 outputs",
    )
    parser.add_argument(
        "--time_col",
        type=str,
        default="time_stamp",
        help="按时间顺序划分时的时间列名，默认 time_stamp",
    )
    args = parser.parse_args()

    cur_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = args.input if os.path.isabs(args.input) else os.path.join(cur_dir, args.input)
    output_dir = args.output if os.path.isabs(args.output) else os.path.join(cur_dir, args.output)

    df = load_data(input_path)

    if args.time_col and args.time_col in df.columns:
        train_df, val_df, test_df = chronological_split(df, args.time_col)
    else:
        train_df, val_df, test_df = random_split(df)

    save_splits(train_df, val_df, test_df, output_dir)


if __name__ == "__main__":
    main()