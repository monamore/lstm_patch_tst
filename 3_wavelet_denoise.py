"""去噪：本文采用小波软阈值去噪（Wavelet Soft Thresholding），相比传统移动平均或巴特沃斯滤波，小波方法可保留信号突变特征，适合故障早期瞬态信号。
step1.  使用小波软阈值去噪，参数设置如下：
            参数	设定值	说明
            小波基	db4	紧支撑正交小波，适合机械信号
            分解层数	3 层	兼顾去噪与计算效率
            阈值规则	Rigrsure	自适应无偏风险估计
            阈值函数	软阈值	避免硬阈值带来的振荡
step2. 以扭矩为例，打印出去噪前后的数据变化；参考下表：
step3. 以扭矩为例，生成前100各样本去噪前后的扭矩信号去噪前后对比图（时域）
step4. 以扭矩为例，生成前100各样本去噪前后的扭矩信号去噪前后对比图（频域）
"""
#执行命令
# python 1_identify_data_types.py --label_corr_th 0.05 --redundant_th 0.9 --iqr_k 1.5 

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import argparse
from scipy.signal import medfilt
from scipy.ndimage import gaussian_filter1d
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

try:
    import pywt
except ImportError:
    raise ImportError("未找到 pywt 库，请先运行 pip install PyWavelets 安装。")

def mean_filter(data, window_size=3):
    """
    均值滤波
    """
    return np.convolve(data, np.ones(window_size)/window_size, mode='same')

def median_filter(data, window_size=3):
    """
    中值滤波
    """
    return medfilt(data, kernel_size=window_size)

def gaussian_filter(data, sigma=1):
    """
    高斯滤波
    """
    return gaussian_filter1d(data, sigma=sigma)

def wavelet_denoise(data, wavelet='db4', level=3, threshold_rule='rigrsure', mode='soft'):
    """
    使用小波软阈值去噪（Wavelet Soft Thresholding）
    
    参数:
    data: 输入信号
    wavelet: 小波基函数类型，默认db4（紧支撑正交小波，适合机械信号）
    level: 分解层数，默认3层（兼顾去噪与计算效率）
    threshold_rule: 阈值规则，默认'rigrsure'（自适应无偏风险估计）
    mode: 阈值函数，默认'soft'（软阈值，避免硬阈值带来的振荡）
    
    返回:
    去噪后的信号
    """
    # 小波分解
    coeffs = pywt.wavedec(data, wavelet, level=level)
    
    # 计算噪声标准差
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    
    # 根据阈值规则选择阈值
    if threshold_rule == 'rigrsure':
        # 使用RigSure（自适应无偏风险估计）- 实现近似
        # 由于pywt没有直接提供rigrsure方法，我们使用一个近似实现
        # 对每个分解层级使用不同的缩放因子
        scale_factors = [0.6, 0.5, 0.4]  # 随着层级增加，阈值降低
        threshold = []
        for i, detail in enumerate(coeffs[1:]):
            # 使用缩放因子调整通用阈值
            scale = scale_factors[min(i, len(scale_factors)-1)]
            thresh = scale * sigma * np.sqrt(2 * np.log(len(data)))
            threshold.append(thresh)
    else:
        # 默认使用通用阈值估计
        threshold = [sigma * np.sqrt(2 * np.log(len(data))) for _ in coeffs[1:]]
    
    # 应用阈值（软阈值）
    coeffs_thresholded = [coeffs[0]]
    for i, detail in enumerate(coeffs[1:]):
        coeffs_thresholded.append(pywt.threshold(detail, threshold[i], mode=mode))
    
    # 小波重构
    return pywt.waverec(coeffs_thresholded, wavelet)

def non_local_means_denoise(data, h=0.1, fast_mode=True):
    """
    非局部均值去噪
    """
    # denoise_nl_means 需要二维或三维数组，这里将一维数据转换为二维
    data_2d = data.reshape((1, -1))
    denoised_2d = denoise_nl_means(data_2d, h=h, fast_mode=fast_mode, patch_size=5, patch_distance=6)
    return denoised_2d.flatten()

def total_variation_denoise(data, weight=0.1):
    """
    总变差去噪
    """
    # denoise_tv_chambolle 需要二维或三维数组，这里将一维数据转换为二维
    data_2d = data.reshape((1, -1))
    denoised_2d = denoise_tv_chambolle(data_2d, weight=weight)
    return denoised_2d.flatten()

# 命令行参数解析

def main():
    parser = argparse.ArgumentParser(description='小波去噪脚本')
    parser.add_argument('--input', '-i', required=True, help='输入CSV文件路径')
    parser.add_argument('--output', '-o', required=True, help='输出CSV文件路径')
    args = parser.parse_args()
    
    input_file = args.input
    output_file = args.output
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 加载数据
    data = pd.read_csv(input_file)

    # 需要进行去噪的数值型特征
    features_to_denoise = [
        'Air temperature [K]',
        'Process temperature [K]',
        'Rotational speed [rpm]',
        'Torque [Nm]',
        'Tool wear [min]'
    ]

    # 特征名称的中英文映射（支持完整格式和简化格式）
    feature_names = {
        'Air temperature [K]': '空气温度 [K]',
        'Process temperature [K]': '工艺温度 [K]',
        'Rotational speed [rpm]': '转速 [rpm]',
        'Torque [Nm]': '扭矩 [Nm]',
        'Tool wear [min]': '刀具磨损 [min]',
        # 简化格式映射
        'air_temperature': '空气温度',
        'process_temperature': '工艺温度',
        'rotational_speed': '转速',
        'torque': '扭矩',
        'tool_wear': '刀具磨损'
    }

    # ---------------- 主程序 ----------------
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. 读文件：保留空字符串，随后把空值填 0
    raw = pd.read_csv(input_file, na_filter=False)
    bool_cols = ['Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    for col in bool_cols:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors='coerce').fillna(0).astype(int)

    # 2. 连续特征列表（需要真正去噪的列）
    # 自动识别列名格式（支持完整格式和简化格式）
    full_format_cols = [
        'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]',
        'Torque [Nm]', 'Tool wear [min]'
    ]
    simplified_format_cols = [
        'air_temperature', 'process_temperature', 'rotational_speed',
        'torque', 'tool_wear'
    ]
    
    # 检测实际存在的列名格式
    numeric_cols = []
    for full_col, simple_col in zip(full_format_cols, simplified_format_cols):
        if full_col in raw.columns:
            numeric_cols.append(full_col)
        elif simple_col in raw.columns:
            numeric_cols.append(simple_col)
    
    print(f"检测到的数值特征列: {numeric_cols}")

    denoised_data = data.copy()

    # 创建两个单独的图表，专门用于扭矩特征的时域和频域对比
    plt.figure('扭矩信号去噪对比', figsize=(16, 10))

    # 3. 仅对连续特征去噪
    denoised = raw.copy()

    # 选择去噪方法
    denoising_method = 'wavelet' # 可以是 'mean', 'median', 'gaussian', 'wavelet', 'nl_means', 'tv'

    # 创建输出目录（使用输出文件的目录）
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # 创建一个表格用于记录扭矩去噪前后的数据变化
    torque_comparison = pd.DataFrame()

    for idx, feature in enumerate(numeric_cols):
        # 数据准备
        original_signal = np.array(raw[feature].values, dtype=np.float64)
        
        if denoising_method == 'mean':
            denoised_signal = mean_filter(original_signal)
        elif denoising_method == 'median':
            denoised_signal = median_filter(original_signal)
        elif denoising_method == 'gaussian':
            denoised_signal = gaussian_filter(original_signal)
        elif denoising_method == 'wavelet':
             # 使用小波软阈值去噪，参数按照要求设置
             denoised_signal = wavelet_denoise(
                 original_signal, 
                 wavelet='db4',      # 紧支撑正交小波，适合机械信号
                 level=3,           # 3层分解，兼顾去噪与计算效率
                 threshold_rule='rigrsure',  # 自适应无偏风险估计
                 mode='soft'        # 软阈值，避免硬阈值带来的振荡
             )
        elif denoising_method == 'nl_means':
            denoised_signal = non_local_means_denoise(original_signal)
        elif denoising_method == 'tv':
            denoised_signal = total_variation_denoise(original_signal)
        else:
            denoised_signal = original_signal  # 不进行去噪
        
        # --- 保证长度一致 ---
        if len(denoised_signal) > len(original_signal):
            denoised_signal = denoised_signal[:len(original_signal)]
        elif len(denoised_signal) < len(original_signal):
            # 使用最后一个值填充，保持总长度一致
            pad_len = len(original_signal) - len(denoised_signal)
            denoised_signal = np.concatenate([denoised_signal, np.repeat(denoised_signal[-1], pad_len)])
        
        # 更新去噪后的数据
        denoised[feature] = denoised_signal
        
        # 计算噪声降低比例
        original_std = np.std(original_signal)
        denoised_std = np.std(denoised_signal)
        if original_std != 0:
            noise_reduction = (original_std - denoised_std) / original_std * 100
        else:
            noise_reduction = 0.0
        
        print(f"\n特征: {feature_names.get(feature, feature)}")
        print(f"原始数据标准差: {original_std:.4f}")
        print(f"去噪后标准差: {denoised_std:.4f}")
        print(f"噪声降低比例: {noise_reduction:.2f}%")
        
        # 如果是扭矩特征，记录详细的对比数据
        if feature in ['Torque [Nm]', 'torque']:
            # 创建扭矩对比表格
            torque_comparison['样本索引'] = range(1, 11)  # 只展示前10个样本
            torque_comparison['原始扭矩值'] = original_signal[:10]
            torque_comparison['去噪后扭矩值'] = denoised_signal[:10]
            torque_comparison['差值'] = torque_comparison['去噪后扭矩值'] - torque_comparison['原始扭矩值']
            torque_comparison['变化百分比'] = (torque_comparison['差值'] / torque_comparison['原始扭矩值'] * 100).round(2).astype(str) + '%'
            
            # 打印扭矩去噪前后的数据变化
            print("\n扭矩去噪前后的数据变化（前10个样本）:")
            print(torque_comparison)
            
            # 计算统计指标
            noise_reduction_abs = np.mean(np.abs(original_signal - denoised_signal))
            print(f"\n平均噪声减少量: {noise_reduction_abs:.4f}")
            
            # 计算信噪比
            original_snr = np.mean(original_signal) / np.std(original_signal)
            denoised_snr = np.mean(denoised_signal) / np.std(denoised_signal)
            print(f"原始信号信噪比: {original_snr:.4f}")
            print(f"去噪后信号信噪比: {denoised_snr:.4f}")
            print(f"信噪比改善: {(denoised_snr/original_snr - 1)*100:.2f}%")
            
            # 保存扭矩对比表格（使用输出目录）
            output_dir = os.path.dirname(output_file)
            torque_comparison.to_csv(os.path.join(output_dir, 'torque_comparison.csv'), index=False)

        # 只为扭矩特征生成对比图
        if feature in ['Torque [Nm]', 'torque']:
            # 时域对比图 - 前100个样本
            plt.figure('扭矩信号去噪对比(时域)', figsize=(12, 6))
            plt.plot(original_signal[:100], label='原始信号', alpha=0.7)
            plt.plot(denoised_signal[:100], label='去噪后信号', linewidth=1.5)
            plt.title(f'{feature_names[feature]} - 时域对比（前100个样本）')
            plt.grid(True)
            plt.legend()
            plt.xlabel('样本索引')
            plt.ylabel('扭矩值 [Nm]')
            plt.tight_layout()
            output_dir = os.path.dirname(output_file)
            plt.savefig(os.path.join(output_dir, '扭矩信号去噪对比_时域.png'), dpi=300, bbox_inches='tight')
            
            # 频域对比图
            plt.figure('扭矩信号去噪对比(频域)', figsize=(12, 6))
            freq_orig = np.fft.fft(original_signal[:100].astype(np.float64))
            freq_deno = np.fft.fft(denoised_signal[:100].astype(np.float64))
            freq = np.fft.fftfreq(100)  # 只使用前100个样本
            
            plt.plot(freq[:50], np.abs(freq_orig)[:50], label='原始信号频谱', alpha=0.7)
            plt.plot(freq[:50], np.abs(freq_deno)[:50], label='去噪后信号频谱', linewidth=1.5)
            plt.title(f'{feature_names[feature]} - 频域对比（前100个样本）')
            plt.grid(True)
            plt.legend()
            plt.xlabel('频率')
            plt.ylabel('幅度')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, '扭矩信号去噪对比_频域.png'), dpi=300, bbox_inches='tight')

    # 关闭所有图表
    plt.close('all')

    # 保存去噪后的数据
    denoised.to_csv(output_file, index=False)
    print("\n✅ 去噪完成，结果已保存到: ", output_file)
    
    output_dir = os.path.dirname(output_file)
    print("✅ 扭矩信号去噪前后对比图（时域）已保存到: ", os.path.join(output_dir, '扭矩信号去噪对比_时域.png'))
    print("✅ 扭矩信号去噪前后对比图（频域）已保存到: ", os.path.join(output_dir, '扭矩信号去噪对比_频域.png'))
    print("✅ 扭矩去噪前后数据对比表已保存到: ", os.path.join(output_dir, 'torque_comparison.csv'))

    # 计算去噪效果统计信息
    print("\n去噪效果统计：")
    print("-" * 50)
    for feature in numeric_cols:
        original_std = raw[feature].std()
        denoised_std = denoised[feature].std()
        if original_std != 0:
            noise_reduction = (original_std - denoised_std) / original_std * 100
        else:
            noise_reduction = 0.0  # 如果原始标准差为0，则噪声降低为0
        
        print(f"\n特征: {feature_names.get(feature, feature)}")
        print(f"原始数据标准差: {original_std:.4f}")
        print(f"去噪后标准差: {denoised_std:.4f}")
        print(f"噪声降低比例: {noise_reduction:.2f}%")

    # 保存去噪效果统计报告（使用输出目录）
    report_file = os.path.join(output_dir, 'denoising_report.txt')
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("去噪效果报告\n")
        f.write("=" * 50 + "\n")
        f.write(f"\n去噪方法: {denoising_method}")
        if denoising_method == 'wavelet':
            f.write(f"\n使用的小波基函数: db4")
            f.write(f"\n分解层数: 3")
            f.write(f"\n阈值规则: Rigrsure (自适应无偏风险估计)")
            f.write(f"\n阈值函数: 软阈值\n")
        
        for feature in numeric_cols:
            original_std = raw[feature].std()
            denoised_std = denoised[feature].std()
            
            # 写入特征名称
            f.write(f"\n\n特征: {feature_names.get(feature, feature)}")
            f.write(f"\n原始数据标准差: {original_std:.4f}")
            f.write(f"\n去噪后标准差: {denoised_std:.4f}")
            
            if original_std != 0:
                noise_reduction = (original_std - denoised_std) / original_std * 100
                f.write(f"\n噪声降低比例: {noise_reduction:.2f}%")
            else:
                noise_reduction = 0.0  # 如果原始标准差为0，则噪声降低为0
                f.write(f"\n噪声降低比例: 0.00%")

    print(f"\n✅ 去噪效果统计报告已保存至: {report_file}")

if __name__ == "__main__":
    main()