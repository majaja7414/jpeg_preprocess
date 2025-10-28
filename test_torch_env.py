import torch

# 1. 檢查 PyTorch 版本 (關鍵是看後面有沒有 +cu121)
print(f"PyTorch Version: {torch.__version__}")

# 2. 核心測試：CUDA 是否可用
is_available = torch.cuda.is_available()
print(f"CUDA Available: {is_available}")

print("-" * 30)

# 3. 如果可用，顯示詳細的 GPU 資訊
if is_available:
    print(f"GPU Count: {torch.cuda.device_count()}")
    print(f"Current GPU ID: {torch.cuda.current_device()}")
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: PyTorch did not detect your GPU.")