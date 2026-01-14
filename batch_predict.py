# -*- coding: utf-8 -*-
"""
批处理脚本：使用NISQA模型对data文件夹中的所有音频文件进行批量处理
只加载模型一次，然后处理所有音频文件
@author: Assistant
"""
from nisqa.NISQA_model import nisqaModel
import os
import glob
import pandas as pd
import argparse

def batch_predict(data_dir, output_dir, pretrained_model_path, file_extensions=['.wav', '.mp3', '.flac', '.m4a'], **kwargs):
    """
    批量处理音频文件的函数
    """
    # 收集所有音频文件
    audio_files = []
    for ext in file_extensions:
        audio_files.extend(glob.glob(os.path.join(data_dir, f"*{ext}"), recursive=True))
        if ext != ext.upper():  # 避免重复添加（如.wav和.WAV）
            audio_files.extend(glob.glob(os.path.join(data_dir, f"*{ext.upper()}"), recursive=True))
    
    # 去除重复项并确保文件存在
    audio_files = list(set(audio_files))  # 去重
    audio_files = [f for f in audio_files if os.path.isfile(f)]  # 确保是文件
    
    if not audio_files:
        print(f"在 {data_dir} 中没有找到音频文件")
        return
    
    print(f"找到 {len(audio_files)} 个音频文件:")
    for f in audio_files:
        print(f"  - {os.path.basename(f)}")
    
    # 确保输出目录存在
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 使用predict_dir模式一次性处理所有文件
    args = {
        'mode': 'predict_dir',
        'pretrained_model': pretrained_model_path,
        'data_dir': data_dir,
        'output_dir': output_dir,  # 结果将保存到此目录
        'csv_file': None,
        'csv_deg': None,
        'deg': None,
        'num_workers': kwargs.get('num_workers', 0),
        'bs': kwargs.get('bs', 1),
        'ms_channel': kwargs.get('ms_channel', None),
        'tr_bs_val': kwargs.get('bs', 1),
        'tr_num_workers': kwargs.get('num_workers', 0),
        'dim': kwargs.get('dim', False),
        'tr_parallel': kwargs.get('tr_parallel', False)
    }
    
    print("\n加载NISQA模型...")
    # 初始化NISQA模型（只加载一次）
    nisqa = nisqaModel(args)
    
    print("开始批量处理...")
    # 执行预测
    results_df = nisqa.predict()
    
    # 重命名列以更清楚地表示文件名
    if 'deg' in results_df.columns:
        results_df = results_df.rename(columns={'deg': 'filename'})
    
    print(f"\n处理完成! 共处理 {len(results_df)} 个文件")
    
    # 保存结果到CSV文件
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        output_csv = os.path.join(output_dir, 'batch_nisqa_results.csv')
        results_df.to_csv(output_csv, index=False)
        print(f"结果已保存到: {output_csv}")
        print("\n处理结果:")
        print(results_df)
    else:
        print("\n处理结果:")
        print(results_df)
    
    return results_df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data', help='包含音频文件的文件夹路径')
    parser.add_argument('--output_dir', type=str, default='output', help='输出结果的文件夹路径')
    parser.add_argument('--pretrained_model', type=str, default='weights/nisqa_mos_only.tar', help='预训练模型路径')
    parser.add_argument('--num_workers', type=int, default=0, help='dataloader的worker数量')
    parser.add_argument('--bs', type=int, default=1, help='批处理大小')
    parser.add_argument('--ms_channel', type=int, help='立体声文件的音频通道')
    parser.add_argument('--file_extensions', type=str, nargs='+', default=['.wav', '.mp3', '.flac', '.m4a'], help='要处理的音频文件扩展名')

    args = parser.parse_args()
    
    # 执行批量预测
    batch_predict(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        pretrained_model_path=args.pretrained_model,
        file_extensions=args.file_extensions,
        num_workers=args.num_workers,
        bs=args.bs,
        ms_channel=args.ms_channel
    )

if __name__ == "__main__":
    main()