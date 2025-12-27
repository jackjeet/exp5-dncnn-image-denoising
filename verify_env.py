# -*- coding: utf-8 -*-
"""环境验证脚本：检查所有依赖是否安装成功"""
import torch
import numpy as np
import cv2
from PIL import Image
from skimage import io, metrics

print("=" * 50)
print("环境验证开始...")
print("=" * 50)

# 检查PyTorch
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")
print(f"CPU 核心数: {torch.get_num_threads()}")

# 检查Numpy
print(f"Numpy 版本: {np.__version__}")

# 检查OpenCV
print(f"OpenCV 版本: {cv2.__version__}")

# 检查Pillow
print(f"Pillow 版本: {Image.__version__}")

# 检查Scikit-Image
print(f"Scikit-Image 版本: {io.__version__}")

print("=" * 50)
print("依赖检查完成！所有库均已安装。")
print("=" * 50)

# 测试基本功能
print("测试基本功能...")
try:
    # 测试张量运算
    x = torch.randn(1, 1, 40, 40)
    print(f"张量运算测试: 成功 (形状: {x.shape})")

    # 测试图像读取
    test_img = np.zeros((256, 256), dtype=np.uint8)
    cv2.imwrite("test_temp.png", test_img)
    img = cv2.imread("test_temp.png", 0)
    print(f"OpenCV 图像读取测试: 成功 (形状: {img.shape})")
    os.remove("test_temp.png")

    print("所有功能测试通过！环境配置正常。")
except Exception as e:
    print(f"功能测试失败: {str(e)}")

print("=" * 50)