#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
9_standar_plc.py
----------------
对滑窗后的 CSV 进行数值标准化（StandardScaler）+ 可选 PCA 降维。
输出：
    1. 标准化/降维后的 CSV（outputs/9_data_standard.csv 默认）
    2. 训练好的 scaler.pkl / pca.pkl 方便推理阶段复用

示例：
    python 9_standar_plc.py \
        --input outputs/3c_sliding.csv \
        --output_csv outputs/9_data_standard.csv \
        --scaler_path outputs/9_scaler.pkl \
        --pca_path outputs/9_pca.pkl \
        --pca_components 0.95
"""

import os
import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def parse_args():
    parser = argparse.ArgumentParser(description="标准化 + PCA 降维脚本")
    parser.add_argument('--input', type=str, default='outputs/3c_sliding.csv', help='输入 CSV')
    parser.add_argument('--output_csv', type=str, default='outputs/9_data_standard.csv', help='输出 CSV')
    parser.add_argument('--scaler_path', type=str, default='outputs/9_scaler.pkl', help='保存 StandardScaler 模型路径')
    parser.add_argument('--pca_path', type=str, default='outputs/9_pca.pkl', help='保存 PCA 模型路径')
    parser.add_argument('--pca_components', type=float, default=0.95,
                        help='PCA 保留维度 (float<1 表示保留累计方差比例, int>1 表示具体维度, 0 或负值表示跳过 PCA)')
    parser.add_argument('--method', choices=['pca', 'patch'], default='pca',
                        help='特征降维方法: pca 或 patch')
    parser.add_argument('--patch_size', type=int, default=10,
                        help='patch 模式下每 patch 包含的特征数量')
    parser.add_argument('--top_k', type=int, default=5,
                        help='patch 模式下保留前 K 个 patch 特征')
    parser.add_argument('--patch_cfg_path', type=str, default='outputs/9_patch_cfg.pkl',
                        help='保存 patch 配置文件路径')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)

    # 读取数据
    print(f"📂 读取数据: {args.input}")
    df = pd.read_csv(args.input)

    if 'Machine failure' in df.columns:
        label_col = 'Machine failure'
    elif 'machine_failure' in df.columns:
        label_col = 'machine_failure'
    else:
        raise ValueError('❌ 未找到标签列 Machine failure / machine_failure')

    def _is_time_col(name: str) -> bool:
        s = str(name).strip().lower().replace('_', ' ').replace('-', ' ')
        return s in ('time stamp', 'timestamp', 'time step', 'timestep')

    # 识别时间列与故障类型列（作为直通列，不参与标准化/降维）
    time_cols = [c for c in df.columns if _is_time_col(c)]
    # 优先选择真实时间戳列（Time stamp/时间戳），若不存在则回退到 Time step
    def _norm(s: str) -> str:
        return str(s).strip().lower().replace('_', ' ').replace('-', ' ')
    pref_stamp = next((c for c in time_cols if _norm(c) in ('time stamp', 'timestamp')), None)
    pref_step = next((c for c in time_cols if _norm(c) in ('time step', 'timestep')), None)
    time_col = pref_stamp or pref_step
    fault_cols_all = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    fault_cols = [c for c in fault_cols_all if c in df.columns]

    # 特征列：排除标签、时间列与故障类型列
    exclude_cols = {label_col}
    if time_col:
        exclude_cols.add(time_col)
    exclude_cols.update(fault_cols)
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    # 筛选特征列：仅保留数值列，自动排除对象/时间戳等非数值列
    feature_cols_numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    if len(feature_cols_numeric) < len(feature_cols):
        dropped = set(feature_cols) - set(feature_cols_numeric)
        print(f"⚠️ 检测到 {len(dropped)} 个非数值列已被排除: {list(dropped)[:10]}{'...' if len(dropped)>10 else ''}")
    feature_cols = feature_cols_numeric

    # --- 缺失值填充（必须在标准化之前完成） ---
    if df[feature_cols].isna().any().any():
        df[feature_cols] = df[feature_cols].fillna(df[feature_cols].mean())
        print("🩹 检测到缺失值，已使用列均值完成填充")

    X = df[feature_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int8)

    # 标准化
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    print("✅ 完成标准化 (mean≈0, std≈1)")

    # 再次确认无 NaN / Inf
    if np.isnan(X_std).any() or np.isinf(X_std).any():
        X_std = np.nan_to_num(X_std, nan=0.0, posinf=0.0, neginf=0.0)
        print("🩹 标准化后仍含 NaN/Inf，已替换为 0")

    # ---- 特征降维 / 选择策略 ----
    if args.method == 'pca':
        if args.pca_components and args.pca_components > 0:
            n_comp = args.pca_components
            # 若传入 >1 的 float, 转为 int 以符合 sklearn 要求
            if isinstance(n_comp, float) and n_comp > 1:
                n_comp = int(n_comp)
            pca = PCA(n_components=n_comp, random_state=42)
            X_pca = pca.fit_transform(X_std)
            print(f"✅ 完成 PCA 降维: 原始维度 {X_std.shape[1]} -> {X_pca.shape[1]} 维 (解释方差比 {pca.explained_variance_ratio_.sum():.3f})")
            X_proc = X_pca
            # 保存 PCA 模型
            joblib.dump(pca, args.pca_path)
            print(f"💾 PCA 模型已保存 -> {args.pca_path}")
            new_feature_cols = [f"PC{i+1}" for i in range(X_pca.shape[1])]
        else:
            X_proc = X_std
            new_feature_cols = feature_cols
            print("ℹ️ 跳过 PCA 环节，输出仍为标准化特征")
    else:  # patch 策略
        patch_size = max(1, args.patch_size)
        top_k = max(1, args.top_k)
        n_features = X_std.shape[1]
        pad_len = (patch_size - n_features % patch_size) % patch_size
        if pad_len > 0:
            X_pad = np.pad(X_std, ((0, 0), (0, pad_len)), mode='constant')
            print(f"ℹ️ 特征维度 {n_features} 不是 patch_size={patch_size} 的倍数，已在右侧补零 {pad_len} 维")
        else:
            X_pad = X_std
        n_patches = X_pad.shape[1] // patch_size
        # (samples, patches, patch_size) → 取平均作为 patch 表征
        X_patch = X_pad.reshape(X_pad.shape[0], n_patches, patch_size).mean(axis=2)
        # 依据样本方差评价 patch 重要性，选择前 K
        variances = X_patch.var(axis=0)
        top_idx = np.argsort(variances)[-top_k:][::-1]
        X_proc = X_patch[:, top_idx]
        new_feature_cols = [f"patch_{i}" for i in top_idx]
        # 保存 patch 配置，便于推理阶段复用
        patch_cfg = {
            'patch_size': patch_size,
            'pad_len': pad_len,
            'top_idx': top_idx.tolist(),
            'feature_cols': feature_cols
        }
        joblib.dump(patch_cfg, args.patch_cfg_path)
        print(f"💾 Patch 配置已保存 -> {args.patch_cfg_path} (patch_size={patch_size}, top_k={top_k})")

    # 保存 scaler
    joblib.dump(scaler, args.scaler_path)
    print(f"💾 StandardScaler 模型已保存 -> {args.scaler_path}")

    # 保存 CSV：输出保留/补充列 TWF/HDF/PWF/OSF/RNF 与 time_stamp
    df_out = pd.DataFrame(X_proc, columns=new_feature_cols)
    # 标签列
    df_out[label_col] = y
    # 故障类型列（若不存在则补 0）
    for c in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']:
        if c in df.columns:
            df_out[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(np.int8)
        else:
            df_out[c] = 0
    # 时间列统一命名为 time_stamp（若存在原始时间列）
    if time_col and time_col in df.columns:
        df_out['time_stamp'] = df[time_col]
    else:
        # 若无时间列，仍创建占位列以满足下游需求
        df_out['time_stamp'] = np.nan

    df_out.to_csv(args.output_csv, index=False)
    print(f"📄 已保存标准化/降维后数据 -> {args.output_csv}")
    print("🎉 数据预处理完成！")


if __name__ == "__main__":
    main()