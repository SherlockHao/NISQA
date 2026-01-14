import subprocess
import sys
import os

def install_packages():
    """安装NISQA项目所需的依赖包"""
    packages = [
        "librosa==0.8.1",
        "matplotlib==3.5.1",
        "numba==0.54.1",
        "numpy==1.20.3",
        "pandas==1.3.5",
        "pyyaml==6.0",
        "scikit-learn==1.0.2",
        "seaborn==0.11.2",
        "tqdm==4.62.3",
        "torch",
        "torchvision",
        "torchaudio"
    ]
    
    print("正在安装依赖包...")
    for package in packages:
        try:
            print(f"正在安装 {package}...")
            result = subprocess.run([sys.executable, "-m", "pip", "install", package], 
                                  cwd=r"C:\workspace\ai_editing\NISQA",
                                  check=True, 
                                  capture_output=True, 
                                  text=True)
            print(f"成功安装 {package}")
        except subprocess.CalledProcessError as e:
            print(f"安装 {package} 失败: {e}")
            print(f"错误输出: {e.stderr}")

if __name__ == "__main__":
    install_packages()
    print("依赖安装完成")