from nisqa.NISQA_model import nisqaModel

# 使用与run_predict.py相同的参数加载模型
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

print("\nModel args:")
for key, value in nisqa_wrapper.model_args.items():
    print(f"  {key}: {value}")