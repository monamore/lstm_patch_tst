"""
step1: 使用SMOTE合成少数类过采样技术，SMOTE方法可以通过插值生成新的少数类样本。
step2: ADASYN则是根据少数类样本的分布生成新的样本。
step3: 调整损失函数[ 调整损失函数，在模型训练过程中，可以通过调整损失函数来处理类别不平衡问题。
例如，为少数类分配更高的权重，使得模型在训练过程中更加关注少数类的样本。]（加权交叉熵）+ 集成学习（如XGBoos[ 梯度提升树，可以通过构建多个弱分类器并加以组合，提高对少数类的识别能力。]t）组合策略。以下是详细原因与对比分析表：
【原因分析】
SMOTE 可合成少数类样本，缓解数据稀缺，避免随机过采样的过拟合风险；
类别权重调整（如 class_weight='balanced' 或自定义权重）在模型训练阶段强化对少数类的惩罚；
集成学习（如XGBoost、LightGBM）对不平衡数据表现优异，且支持类别权重与评估指标（如AUC、F1）优化；

避免欠采样：因少数类仅107条，欠采样会严重损失多数类信息，导致模型泛化能力下降。
并且，将input, output作为执行命令时的参数：
"""
#执行命令：
#python 5_imbalance.py --input outputs/4_data_feature_selected.csv --output outputs/6_data_balanced.csv --method adasyn
#python 5_imbalance.py --input outputs/4_data_feature_selectedLstm.csv --output outputs/6_data_balancedLstm.csv --method adasyn

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE, ADASYN
from ctgan import CTGAN

np.random.seed(42)

# -------------------------- 工具函数 --------------------------
def load_data(file_path: str) -> pd.DataFrame:
    print(f"📂 正在读取数据: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到输入文件: {file_path}")
    data = pd.read_csv(file_path)
    data = data.loc[:, ~data.columns.str.endswith('.1')]  # 删除重复列
    return data

# def standardize_data(df, method='z-score', exclude_cols=None):
#     """标准化数值列并替换原始列"""
#     if exclude_cols is None:
#         exclude_cols = []

#     numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

#     # 1. 先排除指定列
#     # 2. 再排除值域只有 0 或 1 的列（避免独热列再被标准化）
#     cols_to_standardize = [
#         col for col in numeric_cols
#         if col not in exclude_cols and not (
#             df[col].dropna().isin([0, 1]).all()
#         )
#     ]

#     if not cols_to_standardize:
#         print("⚠️ 没有可标准化的数值列")
#         return df.copy()

#     print(f"🧮 使用标准化方法：{method}")
#     df_copy = df.copy()

#     for col in cols_to_standardize:
#         if method == 'min-max':
#             min_val = df_copy[col].min()
#             max_val = df_copy[col].max()
#             if max_val - min_val != 0:
#                 df_copy[col] = (df_copy[col] - min_val) / (max_val - min_val)
#             else:
#                 df_copy[col] = 0 # 或者保持原样，取决于业务需求
#         elif method == 'z-score':
#             mean_val = df_copy[col].mean()
#             std_val = df_copy[col].std()
#             if std_val != 0:
#                 df_copy[col] = (df_copy[col] - mean_val) / std_val
#             else:
#                 df_copy[col] = 0 # 或者保持原样
#         elif method == 'proportion':
#             sum_val = df_copy[col].sum()
#             if sum_val != 0:
#                 df_copy[col] = df_copy[col] / sum_val
#             else:
#                 df_copy[col] = 0 # 或者保持原样
#         else:
#             print(f"⚠️ 未知的标准化方法: {method}，列 {col} 将不进行标准化。")

#     return df_copy

# -------------------------- 主流程 --------------------------
def main():
    CUR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="类别不平衡处理脚本 (支持 SMOTE / ADASYN / CTGAN)")
    parser.add_argument('--input',  type=str, default=os.path.join(CUR, 'outputs', '4_data_feature_selected.csv'),  help='输入 CSV 文件路径')
    parser.add_argument('--output', type=str, default=os.path.join(CUR, 'outputs', '6_data_balanced.csv'),       help='输出 CSV 文件路径')
    parser.add_argument('--method', choices=['smote', 'adasyn'], default='smote', help='中度不平衡时使用的过采样方法')
    args = parser.parse_args()

    INPUT_FILE  = args.input
    OUTPUT_FILE = args.output

    label_col = 'machine_failure'
    discrete_cols = [label_col]

    exclude_standard_cols = ['machine_failure', 'time_stamp']

    df = load_data(INPUT_FILE)



    X = df.drop(columns=[label_col])
    y = df[label_col]

    # 类别不平衡率
    counts = y.value_counts()
    imb_ratio = counts.min() / counts.max()
    print(f"📊 类别分布:\n{counts}\n⚖️ 不平衡率: {imb_ratio:.3f}")

    # ---------- 三种处理策略 ----------
    if imb_ratio >= 0.8:
        print("✅ 轻度不平衡：使用原始数据")
        balanced = df.copy()

    elif imb_ratio >= 0.4:
        if args.method == 'adasyn':
            print("🔁 中度不平衡：使用 ADASYN 过采样")
            sampler = ADASYN(random_state=42)
        else:
            print("🔁 中度不平衡：使用 SMOTE 过采样")
            sampler = SMOTE(random_state=42)

        # df_std = standardize_data(df.copy(), method='z-score', exclude_cols=exclude_standard_cols)
        df_std = df.copy()
        X_std = df_std.drop(columns=[label_col])
        y_std = df_std[label_col]
        X_res, y_res = sampler.fit_resample(X_std, y_std)
        balanced = pd.concat([pd.DataFrame(X_res, columns=X_std.columns), pd.Series(y_res, name=label_col)], axis=1)

    else:
        print("🧪 极度不平衡：使用 CTGAN 合成少数类")
        # df_std = standardize_data(df.copy(), method='z-score', exclude_cols=exclude_standard_cols)
        df_std = df.copy() 

        X_tr, X_te, y_tr, y_te = train_test_split(
            df_std.drop(columns=[label_col]), df_std[label_col],
            test_size=0.2, stratify=df_std[label_col], random_state=42
        )

        minority_class = y_tr.value_counts().idxmin()
        gap = y_tr.value_counts().max() - y_tr.value_counts().min()

        # 准备CTGAN训练数据，从少数类样本中获取不包括time_stamp的特征
        minority_data = X_tr[y_tr == minority_class].copy()
        minority_data[label_col] = minority_class
        
        # 保存time_stamp列，后续生成合成时间戳时需要参考其规律
        time_stamp_col = 'time_stamp'
        minority_time_stamps = None
        if time_stamp_col in minority_data.columns:
            minority_time_stamps = minority_data[time_stamp_col].values
            # 从CTGAN训练数据中排除time_stamp列
            minority_data_for_train = minority_data.drop(columns=[time_stamp_col])
        else:
            minority_data_for_train = minority_data.copy()
            
        # # 训练CTGAN模型
        ctgan = CTGAN(epochs=10)
        ctgan.fit(minority_data_for_train, discrete_columns=[c for c in discrete_cols if c != label_col])
        
        # 生成合成数据（不包含time_stamp列）
        syn_features = ctgan.sample(gap)
        syn_features[label_col] = minority_class
        
        # 为合成数据生成time_stamp，遵循0_synthetic_generator.py的规律
        if time_stamp_col in X_tr.columns and minority_time_stamps is not None:
            # 基于0_synthetic_generator.py的逻辑生成time_stamp
            # 故障样本（machine_failure=1）的时间戳应该比非故障样本更大
            
            # 获取原始time_stamp的统计信息
            ts_min = minority_time_stamps.min()
            ts_max = minority_time_stamps.max()
            ts_mean = minority_time_stamps.mean()
            ts_std = minority_time_stamps.std() if minority_time_stamps.std() != 0 else 1
            
            # 生成合成time_stamp，考虑machine_failure=1的情况应有更大的时间戳
            # 通过添加正向偏移来实现，同时保持在合理范围内
            base_timestamps = np.linspace(ts_min, ts_max, gap)
            
            # 添加与其他特征相关的偏移量，模拟0_synthetic_generator.py中的逻辑
            # 首先为每个样本计算一个基于其他特征的偏移系数
            feature_weights = {
                'air_temperature': 0.1,
                'process_temperature': 0.1,
                'rotational_speed': 0.2,
                'torque': 0.2
            }
            
            # 计算特征偏移量
            feature_offsets = np.zeros(gap)
            for feature, weight in feature_weights.items():
                if feature in syn_features.columns:
                    # 归一化特征值并计算贡献
                    feature_values = syn_features[feature].values
                    if feature_values.max() != feature_values.min():
                        normalized_feature = (feature_values - feature_values.min()) / (feature_values.max() - feature_values.min())
                    else:
                        normalized_feature = np.zeros_like(feature_values)
                    feature_offsets += normalized_feature * weight * ts_std
            
            # 为machine_failure=1的样本添加额外的时间偏移
            # 这模拟了0_synthetic_generator.py中故障样本有更大时间间隔的逻辑
            syn_timestamps = base_timestamps + feature_offsets
            
            # 标准化生成的时间戳，使其分布与原始time_stamp列一致
            # 将生成的time_stamp添加到合成特征中 (不进行标准化)
            syn_features[time_stamp_col] = syn_timestamps.astype(int)
            
        # 合并为最终的合成数据
        syn = syn_features

        train_df = pd.concat([X_tr, y_tr], axis=1)
        syn_df = pd.concat([syn.drop(columns=[label_col]), syn[label_col]], axis=1)
        train_bal = pd.concat([train_df, syn_df]).sample(frac=1).reset_index(drop=True)
        test_df = pd.concat([X_te, y_te], axis=1)
        balanced = pd.concat([train_bal, test_df]).reset_index(drop=True)

    # 离散列还原为整数（如有）
    for col in discrete_cols:
        if col in balanced.columns:
            balanced[col] = balanced[col].round().astype(int)

    # 保存数据
    balanced.to_csv(OUTPUT_FILE, index=False)
    print("\nBalanced machine_failure distribution:")
    print(balanced['machine_failure'].value_counts())
    print(f"✅ 已完成：{OUTPUT_FILE}（共 {balanced.shape[0]} 条样本）")


if __name__ == "__main__":
    main()
