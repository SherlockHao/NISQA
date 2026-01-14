from nisqa.NISQA_model import nisqaModel
import torch

# 首先使用与run_predict.py相同的参数加载模型
args = {
    'mode': 'predict_file',
    'pretrained_model': 'weights/nisqa_mos_only.tar',
    'deg': 'out_yiya_en.wav',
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
    'tr_parallel': False
}

print("Loading model...")
nisqa_wrapper = nisqaModel(args)
print("Model loaded successfully")
print("Model type:", type(nisqa_wrapper.model))

# 查看模型的各个组成部分
model = nisqa_wrapper.model
print("Model architecture:")
print(model)

# 查看子模块
print("\nCNN module:", model.cnn)
print("Time dependency module:", model.time_dependency)
print("Time dependency 2 module:", model.time_dependency_2)
print("Pooling module:", model.pool)

# 测试运行predict函数来了解输入数据格式
print("\nRunning prediction to see input/output shapes...")
try:
    df = nisqa_wrapper.predict()
    print("Prediction completed successfully")
    print("Results:")
    print(df)
except Exception as e:
    print(f"Prediction error (expected for dummy input): {e}")