#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
已完成优化模型分析报告
分析LSTM-PatchTST组合模型和LSTM-CNN模型的优化结果
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_optimization_results():
    """加载优化结果"""
    results = {}
    
    # 加载组合模型结果
    comb_path = "gpu_comb/comb_best_params.json"
    if os.path.exists(comb_path):
        with open(comb_path, 'r', encoding='utf-8') as f:
            results['comb_model'] = json.load(f)
        print("✓ 成功加载LSTM-PatchTST组合模型结果")
    else:
        print("✗ 未找到组合模型结果文件")
    
    # 加载LSTM-CNN模型结果
    lstm_cnn_path = "outputs/lstm_cnn_best_params.json"
    if os.path.exists(lstm_cnn_path):
        with open(lstm_cnn_path, 'r', encoding='utf-8') as f:
            results['lstm_cnn_model'] = json.load(f)
        print("✓ 成功加载LSTM-CNN模型结果")
    else:
        print("✗ 未找到LSTM-CNN模型结果文件")
    
    return results

def analyze_comb_model(comb_data):
    """分析组合模型结果"""
    print("\n=== LSTM-PatchTST组合模型分析 ===")
    
    # 基本性能指标
    print(f"最终AUC: {comb_data.get('final_auc', 'N/A'):.6f}")
    print(f"最终验证损失: {comb_data.get('final_val_loss', 'N/A'):.6f}")
    print(f"优化时间: {comb_data.get('optimization_time', 0)/3600:.2f} 小时")
    print(f"优化策略: {comb_data.get('optimization_strategy', 'N/A')}")
    
    # 最佳参数
    print("\n最佳超参数配置:")
    key_params = [
        'lstm_hidden', 'lstm_layers', 'lstm_dropout', 'lstm_bidirectional',
        'patch_size', 'patch_d_model', 'patch_n_heads', 'patch_layers',
        'seq_len', 'batch_size', 'learning_rate', 'fusion_type'
    ]
    
    for param in key_params:
        if param in comb_data:
            print(f"  {param}: {comb_data[param]}")
    
    # 分阶段优化分析
    if 'stage1_params' in comb_data:
        print("\n分阶段优化结果:")
        print("  阶段1 (LSTM分支):", comb_data['stage1_params'])
        print("  阶段2 (PatchTST分支):", comb_data.get('stage2_params', {}))
        print("  阶段3 (融合优化):", comb_data.get('stage3_params', {}))
    
    return {
        'model_name': 'LSTM-PatchTST组合模型',
        'auc': comb_data.get('final_auc', 0),
        'val_loss': comb_data.get('final_val_loss', float('inf')),
        'optimization_time': comb_data.get('optimization_time', 0),
        'complexity': 'High',
        'strategy': '分阶段贝叶斯优化'
    }

def analyze_lstm_cnn_model(lstm_cnn_data):
    """分析LSTM-CNN模型结果"""
    print("\n=== LSTM-CNN模型分析 ===")
    
    # 基本性能指标
    print(f"最佳AUC: {lstm_cnn_data.get('best_auc', 'N/A')}")
    print(f"优化时间: {lstm_cnn_data.get('optimization_time', 0)/60:.2f} 分钟")
    print(f"试验次数: {lstm_cnn_data.get('n_trials', 'N/A')}")
    
    # 最佳参数
    print("\n最佳超参数配置:")
    key_params = [
        'seq_len', 'cnn_filters', 'cnn_kernel_size', 'cnn_layers',
        'lstm_hidden', 'lstm_layers', 'bidirectional',
        'fusion_dim', 'attention_dim', 'learning_rate', 'batch_size', 'dropout'
    ]
    
    for param in key_params:
        if param in lstm_cnn_data:
            print(f"  {param}: {lstm_cnn_data[param]}")
    
    # 注意：AUC为0可能表示优化过程中出现问题
    auc_value = lstm_cnn_data.get('best_auc', 0)
    if auc_value == 0:
        print("\n⚠️  警告: AUC值为0，可能需要检查优化过程")
    
    return {
        'model_name': 'LSTM-CNN模型',
        'auc': auc_value,
        'val_loss': float('inf'),  # 未记录验证损失
        'optimization_time': lstm_cnn_data.get('optimization_time', 0),
        'complexity': 'Medium',
        'strategy': '贝叶斯优化'
    }

def create_comparison_table(model_summaries):
    """创建模型对比表"""
    print("\n=== 模型性能对比 ===")
    
    df = pd.DataFrame(model_summaries)
    
    # 格式化显示
    print(df.to_string(index=False))
    
    # 保存为CSV
    df.to_csv('completed_models_comparison.csv', index=False, encoding='utf-8-sig')
    print("\n✓ 对比表已保存为 completed_models_comparison.csv")
    
    return df

def create_visualization(model_summaries):
    """创建可视化图表"""
    print("\n=== 生成可视化图表 ===")
    
    df = pd.DataFrame(model_summaries)
    
    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('已完成模型优化结果对比', fontsize=16, fontweight='bold')
    
    # AUC对比
    axes[0, 0].bar(df['model_name'], df['auc'], color=['skyblue', 'lightcoral'])
    axes[0, 0].set_title('AUC性能对比')
    axes[0, 0].set_ylabel('AUC值')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 优化时间对比
    axes[0, 1].bar(df['model_name'], df['optimization_time']/3600, color=['lightgreen', 'orange'])
    axes[0, 1].set_title('优化时间对比')
    axes[0, 1].set_ylabel('时间 (小时)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 验证损失对比 (仅对有效值)
    valid_loss_df = df[df['val_loss'] != float('inf')]
    if not valid_loss_df.empty:
        axes[1, 0].bar(valid_loss_df['model_name'], valid_loss_df['val_loss'], color=['purple'])
        axes[1, 0].set_title('验证损失对比')
        axes[1, 0].set_ylabel('验证损失')
        axes[1, 0].tick_params(axis='x', rotation=45)
    else:
        axes[1, 0].text(0.5, 0.5, '无有效验证损失数据', ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('验证损失对比')
    
    # 模型复杂度对比
    complexity_counts = df['complexity'].value_counts()
    axes[1, 1].pie(complexity_counts.values, labels=complexity_counts.index, autopct='%1.1f%%')
    axes[1, 1].set_title('模型复杂度分布')
    
    plt.tight_layout()
    plt.savefig('completed_models_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ 可视化图表已保存为 completed_models_comparison.png")

def generate_recommendations():
    """生成建议"""
    print("\n=== 优化建议 ===")
    
    recommendations = [
        "1. LSTM-PatchTST组合模型表现优异 (AUC: 0.998)",
        "2. 组合模型的分阶段优化策略效果显著",
        "3. LSTM-CNN模型需要进一步调试 (AUC为0)",
        "4. 建议等待LSTM单模型优化完成后进行全面对比",
        "5. 考虑将组合模型作为主要候选模型",
        "6. 需要在测试集上验证最终性能"
    ]
    
    for rec in recommendations:
        print(rec)
    
    return recommendations

def main():
    """主函数"""
    print("已完成模型优化结果分析")
    print("=" * 50)
    
    # 加载结果
    results = load_optimization_results()
    
    if not results:
        print("未找到任何优化结果文件")
        return
    
    # 分析各模型
    model_summaries = []
    
    if 'comb_model' in results:
        comb_summary = analyze_comb_model(results['comb_model'])
        model_summaries.append(comb_summary)
    
    if 'lstm_cnn_model' in results:
        lstm_cnn_summary = analyze_lstm_cnn_model(results['lstm_cnn_model'])
        model_summaries.append(lstm_cnn_summary)
    
    # 创建对比分析
    if model_summaries:
        comparison_df = create_comparison_table(model_summaries)
        create_visualization(model_summaries)
        recommendations = generate_recommendations()
        
        # 保存完整分析报告
        report = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'completed_models': len(model_summaries),
            'model_summaries': model_summaries,
            'recommendations': recommendations,
            'next_steps': [
                '等待LSTM单模型优化完成',
                '进行全面性能对比',
                '在测试集上验证性能',
                '选择最佳模型进行部署'
            ]
        }
        
        with open('completed_models_analysis_report.json', 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ 完整分析报告已保存为 completed_models_analysis_report.json")
    
    print("\n=== 分析完成 ===")

if __name__ == "__main__":
    main()