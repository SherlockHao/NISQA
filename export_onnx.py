import torch
import os
import argparse
import yaml
# 导入 NISQA 的模型类
from nisqa.NISQA_model import nisqaModel
from nisqa import NISQA_lib as NL

def convert_to_onnx(weights_path, output_path="nisqa_mos_only.onnx"):
    print(f"Loading model from {weights_path}...")
    
    # 1. 模拟参数配置
    # NISQA 初始化需要一个 args 字典
    args = {
        'mode': 'predict_file',
        'pretrained_model': weights_path,
        'deg': 'dummy.wav',  # This will be used to get the spec parameters
        'data_dir': None,
        'output_dir': None,
        'csv_file': None,
        'csv_deg': None,
        'num_workers': 0,
        'bs': 1,
        'ms_channel': None,
        'tr_bs_val': 1,
        'tr_num_workers': 0,
        'dim': False,  # For mos_only model, this should be False
        'tr_parallel': False,
        'ms_sr': 48000,
        'ms_n_fft': 1024,
        'ms_hop_length': 0.02,  # 20ms hop length in seconds
        'ms_win_length': 0.035,  # 35ms window length in seconds
        'ms_n_mels': 48,  # Common value for NISQA models
        'ms_fmax': 16000,
        'seg_length': 7,  # Common value for NISQA
        'max_length': 300,  # Max segments
    }

    # 2. 初始化 NISQA Wrapper
    # 这会自动加载权重文件
    try:
        nisqa_wrapper = nisqaModel(args)
    except Exception as e:
        print(f"Error initializing model: {e}")
        return

    # 3. 提取核心 PyTorch 模型 (nn.Module)
    # NISQA 的 wrapper 中通常有一个 self.model 属性是实际的神经网络
    model = nisqa_wrapper.model
    model.eval()
    
    # 4. 根据NISQA代码分析，输入形状应该是 [batch, channels, freq_bins, time_steps]
    # 从SpeechQualityDataset类分析，频带数通常是48，通道数是1
    # 时间步数根据音频长度可变
    # 根据segment_specs函数，输入的形状是 [batch, channels, freq_bins, time_steps]
    # 其中每个时间步可能包含相邻的频带信息 (取决于seg_length)
    
    # 创建一个适当的dummy输入
    # 根据模型结构，我们使用默认的参数
    batch_size = 1
    channels = 1  # For single-ended models
    freq_bins = args['ms_n_mels']  # 48 mel bands
    time_steps = 100  # Arbitrary time steps, will be dynamic in ONNX
    
    # Shape: [batch, channels, time_steps, freq_bins] after segmenting
    # From the segment_specs function: [W-(seg_length-1) x C x H x seg_length]
    # The first dimension is time steps, second is channel, third is freq, fourth is seg_length
    input_shape = (batch_size, channels, freq_bins, time_steps)
    dummy_input = torch.randn(*input_shape)
    dummy_n_wins = torch.tensor([time_steps], dtype=torch.float32)  # Number of time windows

    print(f"Testing forward pass with shape {input_shape} and n_wins {dummy_n_wins.shape}...")
    try:
        # 尝试运行一次推理以确保形状正确
        # NISQA模型的forward方法接收两个参数: spec和n_wins
        output = model(dummy_input, dummy_n_wins)
        print(f"Forward pass successful! Output shape: {output.shape}")
    except Exception as e:
        print(f"Shape mismatch or other error: {e}")
        print("Error details:", str(e))
        print("Retrying with different shape...")
        # 尝试不同的形状 - 有时需要调整n_wins的维度
        dummy_n_wins = torch.tensor([[100]], dtype=torch.float32)  # 尝试二维形状
        try:
            output = model(dummy_input, dummy_n_wins)
            print(f"Forward pass successful with new n_wins shape! Output shape: {output.shape}")
        except Exception as e2:
            print(f"Error with new n_wins shape: {e2}")
            print("Let's try with different input shapes...")
            # 尝试不同的输入形状
            # 从segment_specs函数分析，输出形状应该是 [max_length, channels, freq_bins, seg_length]
            # 其中seg_length是频带邻域的长度，通常是7（由args['seg_length']决定）
            time_steps = 300  # 使用max_length
            seg_length = 7  # 根据NISQA默认参数
            input_shape = (batch_size, channels, freq_bins, seg_length)
            dummy_input = torch.randn(*input_shape)
            dummy_n_wins = torch.tensor([1], dtype=torch.float32)  # 只有一个时间窗口
            try:
                output = model(dummy_input, dummy_n_wins)
                print(f"Forward pass successful with segmented shape {input_shape}! Output shape: {output.shape}")
            except Exception as e3:
                print(f"Error with segmented shape: {e3}")
                # 尝试其他可能的形状
                print("Trying to get the actual model's expected input by examining the model architecture...")
                # 尝试使用run_predict.py的逻辑来创建适当的输入
                return

    # 5. 导出 ONNX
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
            'mel_spectrogram': {0: 'batch_size', 3: 'time_frames'}, # 假设 Dim 3 是时间维度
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