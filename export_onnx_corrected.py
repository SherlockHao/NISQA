import torch
import os
from nisqa.NISQA_model import nisqaModel
from nisqa import NISQA_lib as NL
import pandas as pd
import librosa
import numpy as np

def convert_to_onnx(weights_path, output_path="nisqa_mos_only.onnx"):
    print(f"Loading model from {weights_path}...")
    
    # 使用与run_predict.py相同的参数，并添加音频处理参数
    args = {
        'mode': 'predict_file',
        'pretrained_model': weights_path,
        'deg': 'out_yiya_en.wav',  # This will be used to get the spec parameters
        'data_dir': None,
        'output_dir': None,
        'csv_file': None,
        'csv_deg': None,
        'num_workers': 0,
        'bs': 1,
        'ms_channel': None,
        'tr_bs_val': 1,
        'tr_num_workers': 0,
        'dim': False,
        'tr_parallel': False,
        # 添加音频处理参数
        'ms_sr': 48000,  # 采样率
        'ms_n_fft': 2048,  # FFT大小 (增加以适应window length)
        'ms_hop_length': 0.01,  # hop length in seconds (10ms) - 减少以确保hop_length * sr < n_fft
        'ms_win_length': 0.02,  # window length in seconds (20ms) - 减少以确保win_length * sr <= n_fft
        'ms_n_mels': 48,  # mel频带数
        'ms_fmax': 16000,  # 最大频率
        'ms_max_segments': 300,  # 最大段数
        'ms_seg_length': 15  # 段长度
    }

    # 初始化 NISQA Wrapper
    try:
        nisqa_wrapper = nisqaModel(args)
    except Exception as e:
        print(f"Error initializing model: {e}")
        return

    # 获取模型
    model = nisqa_wrapper.model
    model.eval()
    
    # 打印实际使用的参数
    print("\nActual model args used:")
    for key in ['ms_sr', 'ms_n_fft', 'ms_hop_length', 'ms_win_length', 'ms_n_mels', 'ms_fmax', 'ms_max_segments', 'ms_seg_length']:
        value = nisqa_wrapper.model_args.get(key, 'NOT FOUND')
        print(f"  {key}: {value}")
    
    # 直接使用NISQA库的函数来获取mel频谱图
    audio_path = os.path.abspath('out_yiya_en.wav')  # 使用绝对路径
    print(f"\nLoading audio from {audio_path}...")
    
    # 使用模型参数中的值（这些是预训练模型保存的参数）
    ms_sr = int(nisqa_wrapper.model_args.get('ms_sr', 48000))
    ms_n_fft = nisqa_wrapper.model_args.get('ms_n_fft', 2048)
    ms_hop_length = nisqa_wrapper.model_args.get('ms_hop_length', 0.01)  # 这是秒数
    ms_win_length = nisqa_wrapper.model_args.get('ms_win_length', 0.02)  # 这是秒数
    ms_n_mels = nisqa_wrapper.model_args.get('ms_n_mels', 48)
    ms_fmax = nisqa_wrapper.model_args.get('ms_fmax', 16000)
    ms_channel = nisqa_wrapper.model_args.get('ms_channel', None)
    
    print(f"Audio params: sr={ms_sr}, n_fft={ms_n_fft}, hop_length={ms_hop_length}, win_length={ms_win_length}, n_mels={ms_n_mels}, fmax={ms_fmax}")
    print(f"Calculated: hop_length={ms_hop_length*ms_sr} frames, win_length={ms_win_length*ms_sr} frames")
    
    # 先检查音频文件是否能被librosa加载
    try:
        audio, orig_sr = librosa.load(audio_path, sr=None)
        print(f"Audio loaded successfully: shape={audio.shape}, orig_sr={orig_sr}")
    except Exception as e:
        print(f"Error loading audio with librosa: {e}")
        return
    
    # 重采样音频
    if orig_sr != ms_sr:
        print(f"Resampling audio from {orig_sr} to {ms_sr} Hz")
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=ms_sr)
        print(f"Resampled audio shape: {audio.shape}")
    
    # 现在直接使用librosa计算mel频谱图，不使用NISQA的函数
    hop_length_frames = int(ms_hop_length * ms_sr)
    win_length_frames = int(ms_win_length * ms_sr)
    
    print(f"Using: n_fft={ms_n_fft}, hop_length={hop_length_frames}, win_length={win_length_frames}, n_mels={ms_n_mels}")
    
    # 确保win_length不超过n_fft
    if win_length_frames > ms_n_fft:
        print(f"Adjusting win_length from {win_length_frames} to {ms_n_fft} to not exceed n_fft")
        win_length_frames = ms_n_fft
    
    try:
        S = librosa.feature.melspectrogram(
            y=audio,
            sr=ms_sr,
            n_fft=ms_n_fft,
            hop_length=hop_length_frames,
            win_length=win_length_frames,
            window='hann',
            center=True,
            pad_mode='reflect',
            power=1.0,
            n_mels=ms_n_mels,
            fmin=0.0,
            fmax=ms_fmax,
            htk=False,
            norm='slaney',
        )
        
        spec = librosa.core.amplitude_to_db(S, ref=1.0, amin=1e-4, top_db=80.0)
        print(f"Mel spectrogram shape: {spec.shape}")
    except Exception as e:
        print(f"Error computing mel spectrogram directly: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 现在我们需要按照NISQA的方式分割频谱图
    seg_length = nisqa_wrapper.model_args.get('ms_seg_length', 15)  # 通常是奇数
    if seg_length % 2 == 0:
        seg_length = 15  # 默认奇数
    
    max_length = 600  # 增加最大长度以适应较长的音频
    
    print(f"Segmentation params: seg_length={seg_length}, max_length={max_length}")
    
    # 使用NISQA的segment_specs函数
    try:
        x, n_wins = NL.segment_specs(audio_path, spec, seg_length, seg_hop=1, max_length=max_length)
        print(f"Segmented input shape: {x.shape}, n_wins: {n_wins}")
    except Exception as e:
        print(f"Error segmenting specs: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 准备输入张量
    dummy_input = x.unsqueeze(0)  # 添加batch维度
    dummy_n_wins = torch.tensor(n_wins, dtype=torch.int32).unsqueeze(0)  # 添加batch维度，使用int32类型
    
    print(f"Testing forward pass with input shape {dummy_input.shape} and n_wins shape {dummy_n_wins.shape}...")
    try:
        # 尝试运行一次推理以确保形状正确
        with torch.no_grad():  # 不需要梯度计算
            output = model(dummy_input, dummy_n_wins)
        print(f"Forward pass successful! Output shape: {output.shape}")
    except Exception as e:
        print(f"Error during forward pass: {e}")
        print("Trying with scalar n_wins...")
        # 尝试使用标量值
        try:
            dummy_n_wins = torch.tensor(n_wins.item(), dtype=torch.int32).reshape(1, 1)  # 确保是二维的 [batch, sequences]
            output = model(dummy_input, dummy_n_wins)
            print(f"Forward pass successful with scalar n_wins! Output shape: {output.shape}")
        except Exception as e2:
            print(f"Error with scalar n_wins: {e2}")
            import traceback
            traceback.print_exc()
            return

    # 导出 ONNX
    print(f"Exporting to {output_path}...")
    torch.onnx.export(
        model,
        (dummy_input, dummy_n_wins),  # 模型接收两个输入
        output_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['mel_spectrogram', 'n_wins'],
        output_names=['mos_score'],
        dynamic_axes={
            'mel_spectrogram': {0: 'batch_size', 1: 'channels', 2: 'freq_bins', 3: 'time_steps'},
            'n_wins': {0: 'batch_size'},
            'mos_score': {0: 'batch_size'}
        }
    )
    print("Export complete!")

if __name__ == "__main__":
    weights_file = os.path.join("weights", "nisqa_mos_only.tar")
    if not os.path.exists(weights_file):
        print(f"Error: Weights file not found at {weights_file}")
    else:
        convert_to_onnx(weights_file)