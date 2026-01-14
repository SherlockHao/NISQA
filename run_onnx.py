import onnxruntime as ort
import numpy as np
import os
import torch
import librosa
import argparse

# 导入 NISQA 库用于预处理 (确保脚本在 NISQA 根目录)
# 我们需要模仿 nisqaModel._get_spec 的行为
from nisqa.NISQA_lib import load_audio, get_librosa_melspec

def preprocess_audio(audio_path, target_sr=48000):
    """
    使用 NISQA 源码逻辑加载音频并计算 Mel 频谱。
    注意：NISQA 的默认 SR 通常是 48000 或 16000，取决于具体配置。
    nisqa_mos_only 通常是 48k 或者是宽带模型。
    我们将尝试复用库函数。
    """
    # 1. 加载音频
    audio, sr = librosa.load(audio_path, sr=None) # 加载原始采样率
    
    # NISQA 内部预处理逻辑 (简化版参考)
    # 实际项目中，最好实例化 nisqaModel 类来调用它的私有方法 _get_spec，
    # 但为了演示清晰，我们手动构建，或者利用 NISQA_lib 中的函数
    
    # 假设配置参数 (参考 NISQA 默认 config)
    # 这些参数必须与训练模型时一致
    params = {
        'sr': 48000, 
        'n_fft': 2048, 
        'hop_length': 512, 
        'n_mels': 48,
        'fmin': 20,
        'fmax': 24000
        # 注意：如果你的模型是 16k 的，这里的参数需要调整。
        # nisqa_mos_only.tar 通常对应 config/nisqa.yaml 的配置
    }
    
    # 重采样
    if sr != params['sr']:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=params['sr'])
        
    # 计算 Spectrogram
    # [1, 48, Time]
    spec = librosa.feature.melspectrogram(
        y=audio, 
        sr=params['sr'], 
        n_fft=params['n_fft'], 
        hop_length=params['hop_length'], 
        win_length=params['n_fft'],
        n_mels=params['n_mels'],
        fmin=params['fmin'],
        fmax=params['fmax']
    )
    
    # Log mel
    spec = librosa.power_to_db(spec, ref=np.max)
    
    # 形状调整
    # PyTorch 模型通常需要 [Batch, Channel, Freq, Time]
    # Librosa 输出是 [Freq, Time]
    spec = spec[np.newaxis, np.newaxis, :, :] # -> [1, 1, 48, Time]
    
    return spec.astype(np.float32)

def run_inference(onnx_path, audio_path):
    # 1. 加载 ONNX 模型
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # 2. 预处理音频
    # 更好的方式：如果你有 nisqaModel 实例，可以：
    # ds = nisqaModel(args)
    # spec = ds._get_spec(audio_path)
    # 这里我们使用上面的手动/librosa方式
    print(f"Processing {audio_path}...")
    mel_spec = preprocess_audio(audio_path)
    
    # 3. 推理
    print(f"Running inference (Input shape: {mel_spec.shape})...")
    result = session.run([output_name], {input_name: mel_spec})
    
    # 4. 输出结果
    mos_score = result[0].item()
    print(f"-----------------------------")
    print(f"Predicted MOS: {mos_score:.4f}")
    print(f"-----------------------------")

if __name__ == "__main__":
    # 使用示例
    parser = argparse.ArgumentParser()
    parser.add_argument('--onnx', default='nisqa_mos_only.onnx', help='Path to ONNX model')
    parser.add_argument('--wav', required=True, help='Path to input wav file')
    args = parser.parse_args()
    
    if os.path.exists(args.onnx) and os.path.exists(args.wav):
        run_inference(args.onnx, args.wav)
    else:
        print("File not found.")