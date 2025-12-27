# -*- coding: utf-8 -*-
import os
import time
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
import data_generator as dg

# 训练参数
BATCH_SIZE = 128
EPOCHS = 180
LEARNING_RATE = 1e-3
SAVE_DIR = os.path.join('models', 'DnCNN_BSD300')  # 模型保存目录


class DnCNN(nn.Module):
    """DnCNN模型定义"""

    def __init__(self, depth=17, n_channels=64, image_channels=1):
        super().__init__()
        layers = [nn.Conv2d(image_channels, n_channels, kernel_size=3, padding=1, bias=True),
                  nn.ReLU(inplace=True)]

        # 中间卷积层（带BN和ReLU）
        for _ in range(depth - 2):
            layers.extend([nn.Conv2d(n_channels, n_channels, kernel_size=3, padding=1, bias=False),
                           nn.BatchNorm2d(n_channels, eps=1e-4, momentum=0.95),
                           nn.ReLU(inplace=True)])

        # 输出层（无激活）
        layers.append(nn.Conv2d(n_channels, image_channels, kernel_size=3, padding=1, bias=False))
        self.dncnn = nn.Sequential(*layers)
        self._initialize_weights()

    def forward(self, x):
        """前向传播：输入带噪图，输出残差（带噪图-无噪图）"""
        residual = self.dncnn(x)
        return x - residual

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


class SumSquaredError(nn.Module):
    """自定义损失函数：1/2 * MSE"""

    def forward(self, input, target):
        return torch.nn.functional.mse_loss(input, target, reduction='sum').div_(2)


def find_last_checkpoint(save_dir):
    """找到最后保存的模型epoch"""
    if not os.path.exists(save_dir):
        return 0
    checkpoints = [f for f in os.listdir(save_dir) if f.startswith('model_') and f.endswith('.pth')]
    if not checkpoints:
        return 0
    return max(int(f.split('_')[-1].split('.')[0]) for f in checkpoints)


def log(*args):
    """日志输出"""
    print(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S:"), *args)


if __name__ == '__main__':
    # 创建模型保存目录
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 初始化模型
    model = DnCNN()
    initial_epoch = find_last_checkpoint(SAVE_DIR)

    # 加载历史模型（如果有）- 兼容 PyTorch 2.6+
    if initial_epoch > 0:
        model_path = os.path.join(SAVE_DIR, f'model_{initial_epoch:03d}.pth')
        # 关键修复：添加 weights_only=False 解决 PyTorch 2.6+ 加载错误
        model = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
        log(f"加载历史模型：{model_path}")

    model.train()
    criterion = SumSquaredError()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = MultiStepLR(optimizer, milestones=[30, 60, 90], gamma=0.2)  # 学习率衰减

    # 获取数据加载器
    train_loader = dg.get_dataloader(is_train=True)
    test_loader = dg.get_dataloader(is_train=False)

    # 训练循环
    for epoch in range(initial_epoch, EPOCHS):
        scheduler.step()
        epoch_loss = 0.0
        start_time = time.time()

        # 训练批次
        for batch_idx, (noisy_imgs, clean_imgs) in enumerate(train_loader):
            optimizer.zero_grad()
            denoised_imgs = model(noisy_imgs)
            loss = criterion(denoised_imgs, clean_imgs)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                log(f"Epoch [{epoch + 1}/{EPOCHS}], Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {avg_loss:.6f}")

        # 验证集评估
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for noisy_imgs, clean_imgs in test_loader:
                denoised_imgs = model(noisy_imgs)
                val_loss += criterion(denoised_imgs, clean_imgs).item()

        avg_val_loss = val_loss / len(test_loader)
        elapsed_time = time.time() - start_time
        log(f"Epoch [{epoch + 1}/{EPOCHS}], Val Loss: {avg_val_loss:.6f}, Time: {elapsed_time:.2f}s")

        # 保存模型
        torch.save(model, os.path.join(SAVE_DIR, f'model_{epoch + 1:03d}.pth'))
        log(f"模型保存：{os.path.join(SAVE_DIR, f'model_{epoch + 1:03d}.pth')}")

        model.train()  # 回到训练模式