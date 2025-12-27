# -*- coding: utf-8 -*-
import os
import time
import datetime
import numpy as np
import torch
import torch.nn as nn
from PIL import Image  # 仅使用 PIL 库

# --- 路径配置 ---
TEST_NOISY_DIR = os.path.join("BSD300Dataset-master", "BSD300", "test_image")
TEST_CLEAN_DIR = os.path.join("BSD300Dataset-master", "BSD300", "test_ground")
MODEL_DIR = "."
MODEL_NAME = "model.pth"
SAVE_DIR = "denoised_results"


class DnCNN(nn.Module):
    def __init__(self, depth=17, n_channels=64, image_channels=1):
        super(DnCNN, self).__init__()
        layers = [nn.Conv2d(image_channels, n_channels, kernel_size=3, padding=1, bias=True),
                  nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers.extend([nn.Conv2d(n_channels, n_channels, kernel_size=3, padding=1, bias=False),
                           nn.BatchNorm2d(n_channels, eps=1e-4, momentum=0.95),
                           nn.ReLU(inplace=True)])
        layers.append(nn.Conv2d(n_channels, image_channels, kernel_size=3, padding=1, bias=False))
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):
        residual = self.dncnn(x)
        return x - residual


def log(*args):
    print(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S:"), *args)


if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)
    log(f"结果将保存到：{SAVE_DIR}")

    model_path = os.path.join(MODEL_DIR, MODEL_NAME)
    if not os.path.exists(model_path):
        log(f"错误：模型文件 {model_path} 不存在！")
        exit()

    log(f"正在加载模型：{model_path}")
    model = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
    model.eval()
    log("模型加载成功！")

    image_files = sorted([f for f in os.listdir(TEST_NOISY_DIR) if f.endswith(('.png', '.jpg', '.bmp'))])
    if not image_files:
        log(f"错误：在 '{TEST_NOISY_DIR}' 中未找到任何图像！")
        exit()

    log(f"开始测试，共 {len(image_files)} 张图像...")

    for img_name in image_files:
        # 使用 PIL 读取图像
        noisy_path = os.path.join(TEST_NOISY_DIR, img_name)
        noisy_img_pil = Image.open(noisy_path).convert('L')
        noisy_img = np.array(noisy_img_pil, dtype=np.float32) / 255.0

        start_time = time.time()
        noisy_tensor = torch.from_numpy(noisy_img).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            denoised_tensor = model(noisy_tensor)

        elapsed = time.time() - start_time

        denoised_img = denoised_tensor.squeeze().cpu().numpy()
        denoised_img = np.clip(denoised_img, 0, 1)

        # 使用 PIL 保存图像
        save_path = os.path.join(SAVE_DIR, f"denoised_{img_name}")
        denoised_img_pil = Image.fromarray((denoised_img * 255).astype(np.uint8))
        denoised_img_pil.save(save_path)

        log(f"已处理：{img_name:20s} | 耗时: {elapsed:.3f}s | 保存至: {save_path}")

    log("=" * 60)
    log("所有图像处理完成！")
    log(f"去噪结果已全部保存到 '{SAVE_DIR}' 文件夹中。")