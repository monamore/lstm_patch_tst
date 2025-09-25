# 5_data_standardization.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from scipy.stats import skew
from sklearn.preprocessing import PowerTransformer

np.random.seed(42)

# -------------------------- 工具函数 --------------------------

def apply_yeo_johnson(df: pd.DataFrame, exclude_cols: list | None = None) -> pd.DataFrame:
    """对数值列执行 Yeo-Johnson 变换，可排除指定列。"""
    if exclude_cols is None:
        exclude_cols = []
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    if not num_cols:
        return df
    transformer = PowerTransformer(method="yeo-johnson")
    df[num_cols] = transformer.fit_transform(df[num_cols])
    return df

def pick_scaler(df):
    skewness = df.skew().abs().mean()
    outlier_ratio = ((df < (df.quantile(0.25)-1.5*(df.quantile(0.75)-df.quantile(0.25)))) |
                     (df > (df.quantile(0.75)+1.5*(df.quantile(0.75)-df.quantile(0.25))))).mean().mean()

    if outlier_ratio > 0.05:
        return RobustScaler(), 'robust'
    elif skewness > 1:
        return PowerTransformer(method='yeo-johnson'), 'yeo-johnson'
    else:
        return StandardScaler(), 'z-score'

def window_standardize(arr, method="z-score"):
    if method == "z-score":
        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True) + 1e-6
        return (arr - mean) / std
    if method == "min-max":
        minv = arr.min(axis=1, keepdims=True)
        maxv = arr.max(axis=1, keepdims=True)
        return (arr - minv) / (maxv - minv + 1e-6)
    return arr
    


def analyze_data_for_standardization(df, cols_to_analyze):
    """根据数据分布特征（偏度、异常值）推荐标准化方法"""
    print("📊 正在分析数据以推荐标准化方法...")
    
    # 统计各列的偏度和异常值情况
    skewness_values = {}
    outlier_ratios = {}

    for col in cols_to_analyze:
        if df[col].dtype not in [np.number]:
            continue

        # 计算偏度
        current_skew = skew(df[col].dropna())
        skewness_values[col] = current_skew

        # 简单判断异常值（例如，使用IQR的1.5倍）
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_count = df[(df[col] < lower_bound) | (df[col] > upper_bound)].shape[0]
        total_count = df[col].dropna().shape[0]
        
        if total_count > 0:
            outliers_ratio = outliers_count / total_count
        else:
            outliers_ratio = 0
        outlier_ratios[col] = outliers_ratio

    # 根据统计结果推荐标准化方法
    # 如果大多数列的偏度绝对值较大（例如 > 1）或异常值比例较高（例如 > 0.05），推荐 Z-score
    # 否则，如果数据分布相对均匀且异常值不多，可以考虑 Min-Max
    
    # 阈值设定
    SKEW_THRESHOLD = 1.0
    OUTLIER_RATIO_THRESHOLD = 0.05

    # 统计满足条件的列数
    skewed_cols_count = sum(1 for s in skewness_values.values() if abs(s) > SKEW_THRESHOLD)
    outlier_heavy_cols_count = sum(1 for r in outlier_ratios.values() if r > OUTLIER_RATIO_THRESHOLD)

    total_numeric_cols = len(cols_to_analyze)
    
    if total_numeric_cols == 0:
        print("⚠️ 没有数值列可供分析，默认推荐 Z-score。")
        return 'z-score'

    # 如果超过一半的列存在明显偏度或异常值，推荐 Z-score
    if skewed_cols_count / total_numeric_cols > 0.5 or outlier_heavy_cols_count / total_numeric_cols > 0.5:
        recommendation = 'z-score'
    else:
        recommendation = 'min-max' # 否则推荐 Min-Max

    print(f"✅ 推荐的标准化方法: {recommendation}")
    return recommendation


def load_data(file_path: str) -> pd.DataFrame:
    """加载数据并清理重复列"""
    print(f"📂 正在读取数据: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到输入文件: {file_path}")
    data = pd.read_csv(file_path)

    # 删除所有 .1 结尾的重复列
    data = data.loc[:, ~data.columns.str.endswith('.1')]

    print(f"✅ 数据形状: {data.shape}")
    print("📋 数据列名:", data.columns.tolist())
    return data

def standardize_data(df, method='min-max', exclude_cols=None):
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # 1. 先排除指定列
    # 2. 再排除值域只有 0 或 1 的列（避免独热列再被标准化）
    cols_to_standardize = [
        col for col in numeric_cols
        if col not in exclude_cols and not (
            df[col].dropna().isin([0, 1]).all()
        )
    ]
    if not cols_to_standardize:
        print("⚠️ 没有可标准化的数值列")
        return df.copy()

    print(f"🧮 使用标准化方法：{method}")
    df_copy = df.copy()

    """标准化数值列并替换原始列"""
    # 在 standardize_data 里调用
    scaler, method_name = pick_scaler(df[cols_to_standardize])
    print(f"🧮 使用标准化方法：{method_name}")
    df_copy[cols_to_standardize] = scaler.fit_transform(df_copy[cols_to_standardize])

    for col in cols_to_standardize:
        if method == 'min-max':
            min_val = df_copy[col].min()
            max_val = df_copy[col].max()
            if max_val - min_val != 0:
                df_copy[col] = (df_copy[col] - min_val) / (max_val - min_val)
            else:
                df_copy[col] = 0 # 或者保持原样，取决于业务需求
        elif method == 'z-score':
            mean_val = df_copy[col].mean()
            std_val = df_copy[col].std()
            if std_val != 0:
                df_copy[col] = (df_copy[col] - mean_val) / std_val
            else:
                df_copy[col] = 0 # 或者保持原样
        elif method == 'proportion':
            sum_val = df_copy[col].sum()
            if sum_val != 0:
                df_copy[col] = df_copy[col] / sum_val
            else:
                df_copy[col] = 0 # 或者保持原样
        else:
            print(f"⚠️ 未知的标准化方法: {method}，列 {col} 将不进行标准化。")

    return df_copy
    if exclude_cols is None:
        exclude_cols = []
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # 1. 先排除指定列
    # 2. 再排除值域只有 0 或 1 的列（避免独热列再被标准化）
    to_scale = [
        col for col in numeric_cols
        if col not in exclude_cols and not (
            df[col].dropna().isin([0, 1]).all()
        )
    ]

    if not to_scale:
        return df.copy()

    scaler, name = pick_scaler(df[to_scale])
    print(f"🧮 使用标准化方法：{name}")
    df[to_scale] = scaler.fit_transform(df[to_scale])
    return df

# def standardize_data(df: pd.DataFrame) -> pd.DataFrame:
    # """标准化数值列并替换原始列"""

    # # 替换非数值列
    # for col in ['product_id', 'type']:
    #     if col in df.columns and not np.issubdtype(df[col].dtype, np.number):
    #         print(f"🔄 转换非数值列: {col}")
    #         df[col] = convert_ascii(df[col])

    # numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # exclude_cols = ['machine_failure', 'twf', 'hdf', 'pwf', 'osf', 'rnf']
    # cols_to_standardize = [col for col in numeric_cols if col not in exclude_cols]

    # if len(cols_to_standardize) == 0:
    #     print("⚠️ 没有可标准化的数值列")
    #     return df.copy()

    # # 自动选择 scaler
    # scaler, method_name = pick_scaler(df[cols_to_standardize])
    # print(f"🧮 选择的标准化方法：{method_name}")
    # print(f"📐 标准化列数: {len(cols_to_standardize)}")

    # # 替换原始列
    # df[cols_to_standardize] = scaler.fit_transform(df[cols_to_standardize])
    # return df


def save_data(df: pd.DataFrame, output_path: str):
    """保存标准化后的数据"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"💾 数据已保存到: {output_path}")


def check_standardization_effect(original_df: pd.DataFrame,
                                 standardized_df: pd.DataFrame,
                                 save_dir: str):
    """打印标准化前后均值和方差"""
    os.makedirs(save_dir, exist_ok=True)
    report_path = os.path.join(save_dir, "outputs", "standardization_report.txt")

    numeric_cols = original_df.select_dtypes(include=[np.number]).columns.tolist()

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("标准化前后统计对比\n" + "=" * 60 + "\n")
        f.write(f"{'特征':<20}{'原始均值':>12}{'原始标准差':>12}"
                f"{'标准化均值':>15}{'标准化标准差':>15}\n")
        f.write("-" * 70 + "\n")

        for col in numeric_cols:
            try:
                orig_mean = original_df[col].mean()
                orig_std = original_df[col].std()
                std_mean = standardized_df[col].mean()
                std_std = standardized_df[col].std()
                f.write(f"{col:<20}{orig_mean:>12.4f}{orig_std:>12.4f}"
                        f"{std_mean:>15.4f}{std_std:>15.4f}\n")
                print(f"{col} | μ={orig_mean:.3f} σ={orig_std:.3f} → μ={std_mean:.3f} σ={std_std:.3f}")
            except Exception as e:
                print(f"⚠️ 列 {col} 处理失败: {e}")

    print(f"\n📝 标准化报告已保存: {report_path}")


# -------------------------- 主程序 --------------------------
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(current_dir, 'outputs', '4_data_feature_selected.csv')
    output_file = os.path.join(current_dir, 'outputs', '5_data_standard.csv')

    # 加载数据
    data = load_data(input_file)

    # 定义需要排除标准化的列
    exclude_from_standardization = ['pwf', 'machine_failure', 'time_stamp', 'osf', 'twf', 'hdf']

    # 定义最终输出的列顺序
    final_output_columns = [
        'time_stamp','torque', 'process_temperature',  'air_temperature',
         'rotational_speed','PCA_1','machine_failure'
    ]

    # 自动分析并推荐标准化方法
    cols_to_analyze = [col for col in data.columns if col not in exclude_from_standardization]
    recommended_method = analyze_data_for_standardization(data.copy(), cols_to_analyze)

    # 标准化数据
    standardized_data = standardize_data(data.copy(), method=recommended_method, exclude_cols=exclude_from_standardization)

    # 确保输出文件包含所有指定列，并按照指定顺序排列
    # 检查所有 final_output_columns 是否都在 standardized_data 中
    missing_cols = [col for col in final_output_columns if col not in standardized_data.columns]
    if missing_cols:
        print(f"警告：以下列在标准化后的数据中缺失，将无法包含在最终输出中：{missing_cols}")
    
    # 筛选并重新排序列
    # 只选择 standardized_data 中存在的 final_output_columns
    cols_to_select = [col for col in final_output_columns if col in standardized_data.columns]
    standardized_data = standardized_data[cols_to_select]

    # 检查标准化效果
    check_standardization_effect(data, standardized_data, current_dir)
    # 保存数据
    save_data(standardized_data, output_file)

# 在主流程中插入
# 加入 Yeo-Johnson，可与上面 standardize_data 独立使用
data = apply_yeo_johnson(data.copy(), exclude_cols=exclude_from_standardization)

# 标准化
recommended_method = analyze_data_for_standardization(data.copy(), cols_to_analyze)
standardized_data = standardize_data(
    data.copy(),
    method=recommended_method,
    exclude_cols=exclude_from_standardization,
)

# 滑窗标准化并保存 NPY
window_size = 50
num_feat = standardized_data.drop(columns=exclude_from_standardization).values
windows = np.lib.stride_tricks.sliding_window_view(num_feat, (window_size, num_feat.shape[1]))[:, 0, :, :]

windows_std = window_standardize(windows.reshape(windows.shape[0], -1)).reshape(windows.shape)
np.save(os.path.join(current_dir, "outputs", "5_data_windows_std.npy"), windows_std)

# 保存 CSV 及报告
check_standardization_effect(data, standardized_data, current_dir)
save_data(standardized_data[cols_to_select], output_file)




