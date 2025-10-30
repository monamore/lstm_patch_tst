#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清理优化数据中的标签泄漏特征
"""

import pandas as pd
import os

def clean_optimized_data():
    """清理优化数据，移除故障类型标签"""
    print("=== 清理优化数据中的标签泄漏特征 ===")
    
    # 定义需要移除的故障类型标签
    fault_type_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    
    # 定义保留的特征列（传感器数据）
    sensor_cols = [
        'Air temperature [K]',
        'Process temperature [K]', 
        'Rotational speed [rpm]',
        'Torque [Nm]',
        'Tool wear [min]'
    ]
    
    # 目标标签
    target_col = 'Machine failure'
    
    # 需要清理的文件列表
    files_to_clean = [
        'outputs_optimized/train_lstm_similarity.csv',
        'outputs_optimized/train_lstm.csv',
        'outputs_optimized/val_lstm.csv', 
        'outputs_optimized/test_lstm.csv'
    ]
    
    for file_path in files_to_clean:
        if os.path.exists(file_path):
            print(f"\n处理文件: {file_path}")
            
            # 读取数据
            df = pd.read_csv(file_path)
            print(f"  原始形状: {df.shape}")
            print(f"  原始列名: {df.columns.tolist()}")
            
            # 检查是否包含故障类型标签
            has_fault_labels = any(col in df.columns for col in fault_type_cols)
            
            if has_fault_labels:
                print(f"  ⚠️  发现故障类型标签，正在清理...")
                
                # 只保留传感器特征和目标标签
                cols_to_keep = sensor_cols + [target_col]
                df_clean = df[cols_to_keep].copy()
                
                print(f"  清理后形状: {df_clean.shape}")
                print(f"  清理后列名: {df_clean.columns.tolist()}")
                
                # 保存清理后的数据
                df_clean.to_csv(file_path, index=False)
                print(f"  ✅ 已保存清理后的数据")
                
                # 验证数据质量
                print(f"  数据质量检查:")
                print(f"    - 缺失值: {df_clean.isnull().sum().sum()}")
                print(f"    - 故障样本数: {df_clean[target_col].sum()}")
                print(f"    - 正常样本数: {(df_clean[target_col] == 0).sum()}")
                
            else:
                print(f"  ✅ 数据已经是干净的")
        else:
            print(f"\n文件不存在: {file_path}")

def verify_cleaned_data():
    """验证清理后的数据"""
    print("\n=== 验证清理后的数据 ===")
    
    files_to_verify = [
        'outputs_optimized/train_lstm.csv',
        'outputs_optimized/val_lstm.csv',
        'outputs_optimized/test_lstm.csv'
    ]
    
    fault_type_cols = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    
    for file_path in files_to_verify:
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            print(f"\n{file_path}:")
            print(f"  形状: {df.shape}")
            print(f"  列名: {df.columns.tolist()}")
            
            # 检查是否还有故障类型标签
            remaining_fault_labels = [col for col in fault_type_cols if col in df.columns]
            if remaining_fault_labels:
                print(f"  ⚠️  仍然包含故障类型标签: {remaining_fault_labels}")
            else:
                print(f"  ✅ 已成功移除所有故障类型标签")
            
            # 检查标签分布
            print(f"  标签分布:")
            print(f"    - 故障样本: {df['Machine failure'].sum()}")
            print(f"    - 正常样本: {(df['Machine failure'] == 0).sum()}")
            print(f"    - 故障率: {df['Machine failure'].mean():.4f}")

def main():
    """主函数"""
    print("清理优化数据中的标签泄漏特征")
    print("=" * 50)
    
    # 清理数据
    clean_optimized_data()
    
    # 验证清理结果
    verify_cleaned_data()
    
    print("\n=== 总结 ===")
    print("1. 已移除所有故障类型标签 (TWF, HDF, PWF, OSF, RNF)")
    print("2. 只保留传感器特征和目标标签")
    print("3. 数据现在可以用于公平的模型训练和评估")
    print("4. 建议重新训练模型以获得真实的性能评估")

if __name__ == "__main__":
    main()