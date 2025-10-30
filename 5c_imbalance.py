"""
step1: 使用SMOTE合成少数类过采样技术，SMOTE方法可以通过插值生成新的少数类样本。
step2: ADASYN则是根据少数类样本的分布生成新的样本。
step3: 调整损失函数[ 调整损失函数，在模型训练过程中，可以通过调整损失函数来处理类别不平衡问题。
例如，为少数类分配更高的权重，使得模型在训练过程中更加关注少数类的样本。]（加权交叉熵）+ 集成学习（如XGBoos[ 梯度提升树，可以通过构建多个弱分类器并加以组合，提高对少数类的识别能力。]t）组合策略。以下是详细原因与对比分析表：
【原因分析】
SMOTE 可合成少数类样本，缓解数据稀缺，避免随机过采样的过拟合风险；
类别权重调整（如 weight='auto' 或自定义权重）在模型训练阶段强化对少数类的惩罚；
集成学习（如XGBoost、LightGBM）对不平衡数据表现优异，且支持类别权重与评估指标（如AUC、F1）优化；

避免欠采样：因少数类仅100+条，欠采样会严重损失多数类信息，导致模型泛化能力下降。
并且，将input, output作为执行命令时的参数：
"""

"""
执行命令：new
python 5c_imbalance.py --input outputs/5a_data_timestampLstm.csv --output outputs/5c_data_balanced_lstm.csv --method smote --weight auto
python 5c_imbalance.py --input outputs/5a_data_timestampComb.csv --output outputs/5c_data_balanced_comb.csv --method smote --weight auto

打印维度：
python -c "import pandas as pd; df=pd.read_csv('outputs/6_data_balanced_lstm.csv'); label=[c for c in df.columns if c.lower() in ['machine failure','machine_failure','label']][-1]; has_w='sample_weight' in df.columns; print(f'rows={len(df)}, cols={df.shape[1]}, label={label}, features={df.shape[1] - 1 - (1 if has_w else 0)}, sample_weight={has_w}')"
python -c "import pandas as pd; df=pd.read_csv('outputs/6_data_balanced_comb.csv'); label=[c for c in df.columns if c.lower() in ['machine failure','machine_failure','label']][-1]; has_w='sample_weight' in df.columns; print(f'rows={len(df)}, cols={df.shape[1]}, label={label}, features={df.shape[1] - 1 - (1 if has_w else 0)}, sample_weight={has_w}')"

"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE, ADASYN
# CTGAN import removed; using SMOTE for extreme imbalance

np.random.seed(42)

# -------------------------- 工具函数 --------------------------
def load_data(file_path: str) -> pd.DataFrame:
    print(f"📂 正在读取数据: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到输入文件: {file_path}")
    data = pd.read_csv(file_path)
    data = data.loc[:, ~data.columns.str.endswith('.1')]  # 删除重复列
    return data

# 新增：自动识别标签列（优先 'Machine failure'），兼容历史 'machine_failure' / 'label'
def _detect_label_col(df: pd.DataFrame) -> str:
    if 'Machine failure' in df.columns:
        return 'Machine failure'
    if 'machine_failure' in df.columns:
        return 'machine_failure'
    if 'label' in df.columns:
        return 'label'
    return df.columns[-1]

# 新增：自动识别可能的标签列集合（主标签 + 故障类型）
def _detect_label_cols(df: pd.DataFrame) -> list:
    name_map = {c.lower(): c for c in df.columns}
    candidates = []
    for k in ['machine failure', 'machine_failure', 'label', 'twf', 'hdf', 'pwf', 'osf', 'rnf']:
        if k in name_map:
            candidates.append(name_map[k])
    # 去重并保持原始顺序
    seen = set()
    ordered = []
    for c in candidates:
        if c not in seen:
            ordered.append(c)
            seen.add(c)
    return ordered

# 识别时间列（名称启发 + 采样解析）
def _is_time_col(col_name: str, sample_vals: pd.Series = None) -> bool:
    name = str(col_name).strip().lower()
    # 仅匹配真实时间列名；不包含 'time step'
    time_name_keys = ['timestamp', 'time stamp', 'time_stamp', 'datetime', 'date', 'event_time', 'event timestamp']
    if any(k == name or k in name for k in time_name_keys):
        return True
    # 仅当列为字符串/对象类型时尝试解析为时间
    if sample_vals is not None and (pd.api.types.is_string_dtype(sample_vals) or pd.api.types.is_object_dtype(sample_vals)):
        try:
            s = sample_vals.dropna()
            if s.empty:
                return False
            n = min(len(s), 100)
            pd.to_datetime(s.iloc[:n], errors='raise')
            return True
        except Exception:
            return False
    return False

# 仅保留数值型特征，并排除标签列与时间列/权重列/显式离散标签列
def _build_numeric_X(df: pd.DataFrame, label_col: str, discrete_cols: list) -> pd.DataFrame:
    # 识别时间列
    time_cols = []
    for c in df.columns:
        if _is_time_col(c, df[c] if c in df.columns else None):
            time_cols.append(c)

    drop_cols = set([label_col, 'sample_weight'])
    drop_cols.update(discrete_cols)  # 如 TWF/HDF 等标签列不作为特征
    drop_cols.update(time_cols)

    # 仅数值型列
    num_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
    X_num = df[num_cols].copy()
    if len(num_cols) == 0:
        raise ValueError("未找到可用于 SMOTE 的数值特征列；请检查输入或改用 SMOTENC。")

    print(f"🧹 特征列筛选：数值列 {len(num_cols)} 个；已排除时间列 {time_cols or []}、标签列 {label_col}、离散列 {sorted(set(discrete_cols))}")
    return X_num

# 根据比较结果或固定映射为目标选择方法（SMOTE/ADASYN/无）与是否加权
def _choose_strategy_for_target(target: str, compare_csv_path: str):
    # 固定偏好映射（与用户提供结论保持一致）：优先使用该映射
    pref = {
        'Machine failure': ('smote', True),
        'machine_failure': ('smote', True),
        'HDF': ('smote', True),
        'TWF': ('adasyn', True),
        'OSF': ('adasyn', True),
        'PWF': ('smote', True),
        'RNF': (None, True),  # 极少样本，避免过采样，仅加权或原样
    }
    if target in pref:
        return pref[target]

    method = None  # None 表示不做过采样（Baseline/Tomek 等不在本脚本处理范围）
    use_weight = False
    # 若存在比较结果文件，则按 recall_mean/fpr_mean 综合评分选择
    if compare_csv_path and os.path.exists(compare_csv_path):
        try:
            df_cmp = pd.read_csv(compare_csv_path)
            rows = df_cmp[df_cmp['target'] == target].copy()
            if not rows.empty:
                # 仅考虑与本脚本相关的方法集合
                rows = rows[rows['method'].isin(['Weighted', 'SMOTE', 'SMOTE+Weighted', 'ADASYN', 'ADASYN+Weighted'])].copy()
                if not rows.empty:
                    # 综合评分：优先高召回，其次惩罚较高的误报
                    alpha = 0.2
                    rows['score'] = rows['recall_mean'] - alpha * rows['fpr_mean']
                    best = rows.sort_values(['score', 'recall_mean'], ascending=False).iloc[0]
                    m = str(best['method'])
                    use_weight = ('Weighted' in m)
                    if 'ADASYN' in m:
                        method = 'adasyn'
                    elif 'SMOTE' in m:
                        method = 'smote'
                    else:
                        method = None
        except Exception:
            pass
    return method, use_weight

def _safe_name(label: str) -> str:
    return str(label).strip().lower().replace(' ', '_')

# -------------------------- 主流程 --------------------------
def main():
    CUR = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="类别不平衡处理脚本 (支持 SMOTE / ADASYN / 自动策略选择)")
    parser.add_argument('--input',  type=str, default=os.path.join(CUR, 'outputs', '5a_data_timestampLstm.csv'),  help='输入 CSV 文件路径')
    parser.add_argument('--output', type=str, default=os.path.join(CUR, 'outputs', '5c_data_balanced_comb.csv'),       help='输出 CSV 文件路径（单标签/合并模式）')
    parser.add_argument('--out_dir', type=str, default=os.path.join(CUR, 'outputs'), help='多标签模式下的输出目录')
    parser.add_argument('--method', choices=['smote', 'adasyn'], default='smote', help='手动指定过采样方法（未启用自动选择时生效）')
    parser.add_argument('--types_csv', type=str, default=os.path.join(CUR, 'outputs', '3c_sliding.csv'), help='类型标签来源 CSV（用于补齐 TWF/HDF/PWF/OSF/RNF 列）')
    parser.add_argument('--weight', type=str, default='none', help='加权方式: none | auto | <float>（正类权重，未启用自动选择时生效）')
    parser.add_argument('--auto_best', action='store_true', help='根据 outputs/imbalance_methods_compare.csv 为目标自动选择方法与加权')
    parser.add_argument('--multi', action='store_true', help='对所有标签列分别生成平衡数据集（与 --auto_best 可组合）')
    parser.add_argument('--merged', action='store_true', help='合并模式：以主标签为锚点过采样，保留所有类型列并生成一个综合数据集')
    parser.add_argument('--compare_csv', type=str, default=os.path.join(CUR, 'outputs', 'imbalance_methods_compare.csv'), help='方法比较结果 CSV 路径（用于自动选择）')
    # 新增：切换仅数值特征 vs 保留全部列（默认保留全部列）
    parser.add_argument('--numeric_only', action='store_true', help='仅输出数值特征与目标列（默认保留全部列）')
    args = parser.parse_args()

    INPUT_FILE  = args.input
    OUTPUT_FILE = args.output

    df = load_data(INPUT_FILE)

    # 自动识别主标签列
    label_col = _detect_label_col(df)
    discrete_cols = [label_col]

    exclude_standard_cols = [label_col, 'time_stamp', 'Time stamp', 'Timestamp', 'timestamp']

    # 保留并作为离散列处理的故障类型标签（若存在于输入中）
    fault_type_cols = ['TWF','HDF','PWF','OSF','RNF']
    for c in fault_type_cols:
        if c in df.columns and c not in discrete_cols:
            discrete_cols.append(c)

    # 若输入缺少类型列，尝试从 types_csv 通过 UDI_tN 左连接补齐
    missing_types = [c for c in fault_type_cols if c not in df.columns]
    if missing_types:
        try:
            df_types = pd.read_csv(args.types_csv)
            # 找到两边共同存在的 UDI_tN 列，优先使用最大的 tN
            def t_index(col):
                try:
                    if col.startswith('UDI_t'):
                        return int(col.split('UDI_t')[1])
                except Exception:
                    return None
                return None
            udi_df = [c for c in df.columns if c.startswith('UDI_t')]
            udi_types = [c for c in df_types.columns if c.startswith('UDI_t')]
            common_udi = sorted(set(udi_df).intersection(set(udi_types)), key=t_index)
            if common_udi:
                udi_col = common_udi[-1]  # 选择最大的 tN
                df[udi_col] = df[udi_col].astype(str)
                df_types[udi_col] = df_types[udi_col].astype(str)
                # 仅选择存在的类型列
                join_cols = [udi_col] + [f"{t}_t{t_index(udi_col)}" for t in fault_type_cols if f"{t}_t{t_index(udi_col)}" in df_types.columns]
                df_join = df_types[join_cols].copy()
                df = pd.merge(df, df_join, on=udi_col, how='left')
                # 重命名并填充类型列
                rename_map = {f"{t}_t{t_index(udi_col)}": t for t in fault_type_cols if f"{t}_t{t_index(udi_col)}" in df.columns}
                if rename_map:
                    df.rename(columns=rename_map, inplace=True)
                for t in fault_type_cols:
                    if t in df.columns:
                        df[t] = pd.to_numeric(df[t], errors='coerce').fillna(0).astype(int)
                    else:
                        df[t] = 0
                # 更新离散列集合
                for t in fault_type_cols:
                    if t not in discrete_cols:
                        discrete_cols.append(t)
            else:
                print('⚠️ 未找到共同的 UDI_tN 列，无法从 types_csv 补齐类型列，将以 0 填充。')
                for t in missing_types:
                    df[t] = 0
        except Exception as e:
            print(f'⚠️ 读取或合并 types_csv 失败：{e}，将以 0 填充类型列。')
            for t in missing_types:
                df[t] = 0

    def _process_one_target(df_in: pd.DataFrame, target_col: str, method_arg: str, weight_arg: str, auto_best: bool, compare_csv: str, out_path: str):
        preserve_all = not args.numeric_only
        # 构建离散列集合（目标标签 + 类型标签）
        discrete = [target_col]
        # 确保主标签也不作为特征
        for mfc in ['Machine failure', 'machine_failure']:
            if mfc in df_in.columns and mfc not in discrete:
                discrete.append(mfc)
        for c in ['TWF','HDF','PWF','OSF','RNF']:
            if c in df_in.columns and c not in discrete:
                discrete.append(c)
        # 标识列不作为特征
        if 'UDI' in df_in.columns and 'UDI' not in discrete:
            discrete.append('UDI')

        # 仅数值型特征，排除时间/标签/离散列
        df_std = df_in.copy()
        X_std = _build_numeric_X(df_std, target_col, discrete)
        y_std = pd.to_numeric(df_std[target_col], errors='coerce').fillna(0).astype(int)

        # 类别分布与权重计算（基于原始数据）
        counts = y_std.value_counts()
        neg_count = int((y_std == 0).sum()) if 0 in counts.index else int(counts.max())
        pos_count = int((y_std == 1).sum()) if 1 in counts.index else int(counts.min())
        imb_ratio = (counts.min() / counts.max()) if len(counts) > 1 else 0.0
        print(f"📊 [{target_col}] 类别分布:\n{counts}\n⚖️ 不平衡率: {imb_ratio:.3f}")

        # 选择策略
        if auto_best:
            chosen_method, use_weight = _choose_strategy_for_target(target_col, compare_csv)
            # 自动加权时 pos_weight=neg/pos
            pos_weight_val = (neg_count / max(pos_count, 1)) if use_weight else None
        else:
            chosen_method = method_arg
            # 手动加权解析
            pos_weight_val = None
            w_arg = str(weight_arg).lower() if weight_arg is not None else 'none'
            if w_arg == 'auto':
                pos_weight_val = neg_count / max(pos_count, 1)
            else:
                try:
                    val = float(w_arg)
                    if val > 0:
                        pos_weight_val = val
                except Exception:
                    pos_weight_val = None
            use_weight = (pos_weight_val is not None)

        # 过采样执行
        sampler = None
        if pos_count == 0 or neg_count == 0:
            print(f"⚠️ [{target_col}] 仅单类，跳过过采样，保留原始数据")
            chosen_method = None
        if chosen_method == 'adasyn':
            print(f"🔁 [{target_col}] 使用 ADASYN 过采样")
            sampler = ADASYN(random_state=42)
        elif chosen_method == 'smote':
            print(f"🔁 [{target_col}] 使用 SMOTE 过采样")
            sampler = SMOTE(random_state=42)
        else:
            print(f"ℹ️ [{target_col}] 不执行过采样（Baseline/仅加权）")

        if sampler is not None:
            X_res, y_res = sampler.fit_resample(X_std, y_std)
        else:
            X_res, y_res = X_std.values, y_std.values

        # 构造平衡后的数据集
        balanced_num = pd.concat([pd.DataFrame(X_res, columns=X_std.columns), pd.Series(y_res, name=target_col)], axis=1)

        # 识别新增样本（相对原始数值特征集），仅保留正类新增以满足平衡需求
        def _hash_rows(arr):
            return ["|".join([f"{v:.6f}" for v in row]) for row in arr]
        orig_hash = set(_hash_rows(X_std.values))
        res_hash = _hash_rows(balanced_num[X_std.columns].values)
        add_mask = [(h not in orig_hash) and (int(balanced_num[target_col].iloc[i]) == 1) for i, h in enumerate(res_hash)]
        extras_num = balanced_num.loc[add_mask, :].copy()

        if preserve_all:
            print("🧩 保留全部列：为新增样本补充时间戳/ID/产品/类型等上下文信息")

            # 辅助：根据 Time step 插值时间戳
            def _interp_timestamp_for_step(df_base: pd.DataFrame, tstep_val):
                if ('Time step' not in df_base.columns) or ('Time stamp' not in df_base.columns):
                    return None
                steps = pd.to_numeric(df_base['Time step'], errors='coerce').to_numpy()
                order = np.argsort(steps)
                sorted_steps = steps[order]
                ts_series = pd.to_datetime(df_base['Time stamp'], errors='coerce')
                if np.isnan(tstep_val):
                    return None
                pos = np.searchsorted(sorted_steps, tstep_val)
                if pos <= 0:
                    return ts_series.iloc[order[0]]
                if pos >= len(sorted_steps):
                    return ts_series.iloc[order[-1]]
                li = order[pos - 1]; ri = order[pos]
                ls = steps[li]; rs = steps[ri]
                ld = ts_series.iloc[li]; rd = ts_series.iloc[ri]
                if pd.isna(ld) or pd.isna(rd) or rs == ls:
                    return ld if not pd.isna(ld) else rd
                frac = float((tstep_val - ls) / (rs - ls))
                interp_ns = ld.value + int(frac * (rd.value - ld.value))
                return pd.to_datetime(interp_ns)

            # 辅助：根据 Time step 选择最近的行以复制上下文
            def _nearest_row_by_step(df_base: pd.DataFrame, tstep_val):
                if 'Time step' not in df_base.columns:
                    return None
                steps = pd.to_numeric(df_base['Time step'], errors='coerce').to_numpy()
                order = np.argsort(steps)
                sorted_steps = steps[order]
                pos = np.searchsorted(sorted_steps, tstep_val)
                candidates = []
                if pos > 0:
                    candidates.append(order[pos - 1])
                if pos < len(sorted_steps):
                    candidates.append(order[pos if pos < len(sorted_steps) else -1])
                if not candidates:
                    return None
                pick = min(candidates, key=lambda i: abs(steps[i] - tstep_val))
                return df_base.iloc[pick]

            # 类型分布（在主标签正类中），用于为新增样本赋值 TWF/HDF/PWF/OSF/RNF
            type_cols = [c for c in ['TWF','HDF','PWF','OSF','RNF'] if c in df_in.columns]
            pos_df = df_in[df_in[target_col] == 1] if target_col in df_in.columns else df_in
            type_counts = np.array([int(pos_df[c].sum()) for c in type_cols], dtype=float) if type_cols else np.array([])
            type_probs = None
            if type_cols:
                type_probs = (np.ones(len(type_cols)) / len(type_cols)) if type_counts.sum() == 0 else (type_counts / type_counts.sum())

            # 构造完整新增样本（与 df_in 列一致）
            extras_full = []
            for _, row in extras_num.iterrows():
                one = {}
                # 先写入数值特征列（来自 SMOTE/ADASYN）
                for c in X_std.columns:
                    one[c] = row[c]
                # 目标列
                one[target_col] = int(row[target_col])
                # 时间戳/位置插值
                if 'Time step' in df_in.columns:
                    tstep_val = float(row['Time step']) if 'Time step' in row.index else np.nan
                    # 时间戳
                    ts = _interp_timestamp_for_step(df_in, tstep_val)
                    if ts is not None:
                        # 保持与原格式一致（字符串）
                        one['Time stamp'] = str(ts)
                    # UDI：数值则插值，非数值则选最近邻复制
                    if 'UDI' in df_in.columns:
                        udi_series = df_in['UDI']
                        near = _nearest_row_by_step(df_in, tstep_val)
                        if pd.api.types.is_numeric_dtype(udi_series):
                            # 线性插值 UDI（与时间步对应）
                            if near is not None:
                                one['UDI'] = float(near['UDI'])
                            else:
                                one['UDI'] = float(udi_series.dropna().iloc[0]) if not udi_series.dropna().empty else np.nan
                        else:
                            one['UDI'] = near['UDI'] if near is not None else udi_series.iloc[0]
                    # 最近邻复制产品与类型等上下文
                    near = _nearest_row_by_step(df_in, tstep_val)
                    for ctx_col in ['Product ID','Type']:
                        if ctx_col in df_in.columns:
                            one[ctx_col] = near[ctx_col] if near is not None else df_in[ctx_col].iloc[0]
                # 类型列赋值（若存在）：按分布随机选择一个类型为 1，其余 0
                if type_cols:
                    picks = np.random.choice(len(type_cols), size=1, p=type_probs)
                    for i, tc in enumerate(type_cols):
                        one[tc] = int(picks[0] == i)
                # 其它非特征列复制最近邻（避免丢失上下文）
                # 避免覆盖已设置的列
                for c in df_in.columns:
                    if c in one:
                        continue
                    if c in X_std.columns or c == target_col:
                        continue
                    near = _nearest_row_by_step(df_in, one.get('Time step', np.nan)) if 'Time step' in one else None
                    one[c] = near[c] if (near is not None and c in near) else (df_in[c].iloc[0] if c in df_in.columns else None)
                extras_full.append(one)

            extras_full_df = pd.DataFrame(extras_full, columns=df_in.columns)
            # 合并：原始样本 + 新增样本，并按时间步排序以符合分布规律
            merged_full = pd.concat([df_in.copy(), extras_full_df], axis=0, ignore_index=True)
            if 'Time step' in merged_full.columns:
                merged_full.sort_values('Time step', inplace=True)
                merged_full.reset_index(drop=True, inplace=True)

            # 加权列（按选择）
            if use_weight and pos_weight_val is not None:
                merged_full['sample_weight'] = np.where(merged_full[target_col].astype(int) == 1, float(pos_weight_val), 1.0)
                print(f"⚖️ [{target_col}] 已添加 sample_weight；pos_weight={pos_weight_val:.3f}")
            else:
                print(f"ℹ️ [{target_col}] 未添加加权列")

            # 若用户期望的列顺序存在，则按期望重排
            desired = ['Time step','Time stamp','UDI','Product ID','Type','Rotational speed [rpm]','Tool wear [min]',target_col,'TWF','HDF','PWF','OSF','RNF']
            out_df = merged_full
            if all([(c in merged_full.columns) for c in desired]):
                out_df = merged_full[desired + ([col for col in merged_full.columns if col not in desired])]

            # 保存
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            out_df.to_csv(out_path, index=False)
            print("\nBalanced label distribution:")
            print(out_df[target_col].value_counts())
            print(f"✅ [{target_col}] 已完成（保留全部列）：{out_path}（共 {out_df.shape[0]} 条样本，{out_df.shape[1]} 列）")
        else:
            # 数值特征路径：与原逻辑相同，仅输出数值列 + 目标列
            balanced = balanced_num.copy()
            for col in discrete:
                if col in balanced.columns:
                    balanced[col] = balanced[col].round().clip(lower=0, upper=1).astype(int)
            if use_weight and pos_weight_val is not None:
                balanced['sample_weight'] = np.where(balanced[target_col].astype(int) == 1, float(pos_weight_val), 1.0)
                print(f"⚖️ [{target_col}] 已添加 sample_weight；pos_weight={pos_weight_val:.3f}")
            else:
                print(f"ℹ️ [{target_col}] 未添加加权列")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            balanced.to_csv(out_path, index=False)
            print("\nBalanced label distribution:")
            print(pd.Series(y_res).value_counts())
            print(f"✅ [{target_col}] 已完成：{out_path}（共 {balanced.shape[0]} 条样本）")

        # 记录策略选择
        params_out = os.path.join(CUR, 'outputs', 'smote_params.txt')
        try:
            with open(params_out, 'a', encoding='utf-8') as f:
                f.write(
                    f"input={os.path.basename(INPUT_FILE)}, output={os.path.basename(out_path)}, target={target_col}, method_selected={chosen_method or 'none'}, use_weight={use_weight}, pos_weight={pos_weight_val if pos_weight_val is not None else 'none'}, neg_count={neg_count}, pos_count={pos_count}\n"
                )
        except Exception as e:
            print(f"⚠️ 写入 smote_params.txt 失败：{e}")

        # 策略汇总 CSV
        summary_csv = os.path.join(CUR, 'outputs', '5c_strategy_selected.csv')
        row = {
            'target': target_col,
            'pos': pos_count,
            'neg': neg_count,
            'imb_ratio': round(imb_ratio, 6),
            'method_selected': chosen_method or 'none',
            'use_weight': int(use_weight),
            'pos_weight': round(float(pos_weight_val), 6) if pos_weight_val is not None else '' ,
            'output': os.path.basename(out_path)
        }
        try:
            if not os.path.exists(summary_csv):
                pd.DataFrame([row]).to_csv(summary_csv, index=False)
            else:
                pd.DataFrame([row]).to_csv(summary_csv, mode='a', header=False, index=False)
            print(f"📝 策略已记录：{summary_csv}")
        except Exception as e:
            print(f"⚠️ 写入 {summary_csv} 失败：{e}")

    def _build_merged_dataset(df_in: pd.DataFrame, output_path: str, auto_best: bool, compare_csv: str):
        # 标签列集合
        all_labels = _detect_label_cols(df_in)
        types = [c for c in ['TWF','HDF','PWF','OSF','RNF'] if c in df_in.columns]
        mf_col = None
        for mfc in ['Machine failure', 'machine_failure']:
            if mfc in df_in.columns:
                mf_col = mfc
                break
        # 若无主标签，则按类型列 OR 构造
        if mf_col is None:
            if types:
                df_in['Machine failure'] = (df_in[types].sum(axis=1) > 0).astype(int)
                mf_col = 'Machine failure'
            else:
                mf_col = all_labels[0]
        # 特征列（排除所有标签与权重）
        discrete_all = set(types + [mf_col, 'sample_weight'])
        if 'UDI' in df_in.columns:
            discrete_all.add('UDI')
        X_std = _build_numeric_X(df_in, mf_col, list(discrete_all))
        y_mf = pd.to_numeric(df_in[mf_col], errors='coerce').fillna(0).astype(int)

        # 选择主标签策略
        if auto_best:
            meth, use_w = _choose_strategy_for_target(mf_col, compare_csv)
        else:
            meth, use_w = 'smote', False
        print(f"🔧 合并模式：主标签={mf_col}，方法={meth or 'none'}，加权={use_w}")
        sampler = None
        if meth == 'adasyn':
            sampler = ADASYN(random_state=42)
        elif meth == 'smote':
            sampler = SMOTE(random_state=42)

        # 原始计数
        pos_orig = int((y_mf == 1).sum()); neg_orig = int((y_mf == 0).sum())
        print(f"📊 [主标签] 原始分布：pos={pos_orig}, neg={neg_orig}")

        # 过采样（仅用于生成新增样本；原始样本保持不变）
        extras_df = pd.DataFrame(columns=X_std.columns)
        if sampler is not None and pos_orig > 0 and neg_orig > 0:
            X_res, y_res = sampler.fit_resample(X_std.values, y_mf.values)
            # 基于四舍六入的行哈希识别新增样本（仅保留正类新增）
            def _hash_rows(arr):
                return ["|".join([f"{v:.6f}" for v in row]) for row in arr]
            orig_hash = set(_hash_rows(X_std.values))
            res_hash = _hash_rows(X_res)
            add_mask = [(h not in orig_hash) and (int(y_res[i]) == 1) for i, h in enumerate(res_hash)]
            X_add = X_res[add_mask]
            if len(X_add) > 0:
                extras_df = pd.DataFrame(X_add, columns=X_std.columns)
                print(f"➕ 合并模式新增样本数：{len(extras_df)}")
            else:
                print("ℹ️ 过采样未产生可识别的新增样本（可能已近似覆盖原样本）。")
        else:
            print("ℹ️ 主标签不执行过采样或为单类情况。")

        # 构造输出：原始样本 + 新增样本；保留所有标签列
        out_cols = list(X_std.columns) + [mf_col] + types
        merged = df_in[out_cols].copy()
        # 为新增样本补充标签列：主标签=1；类型按原分布抽样（若存在）
        if len(extras_df) > 0:
            extras_df[mf_col] = 1
            if types:
                # 计算类型在主标签正类中的分布
                pos_df = df_in[df_in[mf_col] == 1]
                cnts = np.array([int(pos_df[t].sum()) for t in types], dtype=float)
                if cnts.sum() == 0:
                    probs = np.ones(len(types)) / len(types)
                else:
                    probs = cnts / cnts.sum()
                picks = np.random.choice(len(types), size=len(extras_df), p=probs)
                for i, t in enumerate(types):
                    extras_df[t] = (picks == i).astype(int)
            # 若无类型列，则不添加
            merged = pd.concat([merged, extras_df[out_cols]], axis=0, ignore_index=True)

        # 加权列：为兼容训练脚本，保留单列 sample_weight（针对主标签）
        pos = int((merged[mf_col] == 1).sum()); neg = int((merged[mf_col] == 0).sum())
        pos_weight_val = (neg_orig / max(pos_orig, 1)) if auto_best else None
        if pos_weight_val is not None:
            merged['sample_weight'] = np.where(merged[mf_col] == 1, float(pos_weight_val), 1.0)
            print(f"⚖️ 合并模式 sample_weight 已添加；pos_weight={pos_weight_val:.3f}")
        else:
            print("ℹ️ 合并模式未添加 sample_weight（可在训练侧按目标计算）。")

        # 保存
        merged.to_csv(output_path, index=False)
        print("\nBalanced label distribution (merged):")
        print(merged[mf_col].value_counts())
        print(f"✅ 合并数据集已保存：{output_path}（{merged.shape[0]} 行，{merged.shape[1]} 列）")

        # 策略记录
        params_out = os.path.join(CUR, 'outputs', 'smote_params.txt')
        try:
            with open(params_out, 'a', encoding='utf-8') as f:
                f.write(
                    f"merged=1, input={os.path.basename(INPUT_FILE)}, output={os.path.basename(output_path)}, main={mf_col}, method_selected={meth or 'none'}, use_weight={use_w}, pos_orig={pos_orig}, neg_orig={neg_orig}\n"
                )
        except Exception as e:
            print(f"⚠️ 写入 smote_params.txt 失败：{e}")

    # 单/多标签处理
    if args.merged:
        _build_merged_dataset(df, OUTPUT_FILE, args.auto_best, args.compare_csv)
    elif args.multi:
        targets = _detect_label_cols(df)
        if not targets:
            targets = [label_col]
        for tgt in targets:
            out_path = os.path.join(args.out_dir, f"5c_balanced_{_safe_name(tgt)}.csv")
            _process_one_target(df, tgt, args.method, args.weight, args.auto_best, args.compare_csv, out_path)
    else:
        _process_one_target(df, label_col, args.method, args.weight, args.auto_best, args.compare_csv, OUTPUT_FILE)


if __name__ == "__main__":
    main()
