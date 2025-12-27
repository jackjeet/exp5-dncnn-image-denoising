# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
from torch.utils.data import Dataset
import torch

# ========== 你的数据集路径（直接填你的实际路径） ==========
TRAIN_NOISY_DIR = os.path.join("BSD300Dataset-master", "BSD300", "train_image")
TRAIN_CLEAN_DIR = os.path.join("BSD300Dataset-master", "BSD300", "train_ground")
TEST_NOISY_DIR = os.path.join("BSD300Dataset-master", "BSD300", "test_image")
TEST_CLEAN_DIR = os.path.join("BSD300Dataset-master", "BSD300", "test_ground")
# ========================================================

patch_size = 40  # 图像块大小（和原代码保持一致）
batch_size = 128


class DenoisingDataset(Dataset):
    """适配你的数据集：直接读取现成的带噪图和无噪图"""

    def __init__(self, noisy_dir, clean_dir, is_train=True):
        super(DenoisingDataset, self).__init__()
        # 获取带噪图和无噪图的文件名列表（确保文件名一一对应）
        self.noisy_paths = sorted(
            [os.path.join(noisy_dir, f) for f in os.listdir(noisy_dir) if f.endswith(('.png', '.jpg'))])
        self.clean_paths = sorted(
            [os.path.join(clean_dir, f) for f in os.listdir(clean_dir) if f.endswith(('.png', '.jpg'))])
        self.is_train = is_train

    def __getitem__(self, index):
        # 读取带噪图和无噪图（灰度图）
        noisy_img = cv2.imread(self.noisy_paths[index], 0)  # 0表示灰度图
        clean_img = cv2.imread(self.clean_paths[index], 0)

        # 训练时：随机裁剪为patch_size大小（和原代码保持一致）
        if self.is_train:
            h, w = noisy_img.shape
            # 随机选裁剪起点
            x = np.random.randint(0, h - patch_size)
            y = np.random.randint(0, w - patch_size)
            noisy_patch = noisy_img[x:x + patch_size, y:y + patch_size]
            clean_patch = clean_img[x:x + patch_size, y:y + patch_size]
        else:
            # 测试时：保留原图大小
            noisy_patch = noisy_img
            clean_patch = clean_img

        # 转为张量（归一化到[0,1]）
        noisy_tensor = torch.from_numpy(noisy_patch.astype(np.float32) / 255.0).unsqueeze(0)  # 形状：[1, H, W]
        clean_tensor = torch.from_numpy(clean_patch.astype(np.float32) / 255.0).unsqueeze(0)

        return noisy_tensor, clean_tensor

    def __len__(self):
        return len(self.noisy_paths)


# ========== 生成训练/测试数据集的函数 ==========
def get_dataloader(is_train=True):
    if is_train:
        dataset = DenoisingDataset(TRAIN_NOISY_DIR, TRAIN_CLEAN_DIR, is_train=True)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
    else:
        dataset = DenoisingDataset(TEST_NOISY_DIR, TEST_CLEAN_DIR, is_train=False)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=0
        )
    return dataloader


if __name__ == '__main__':
    # 测试数据加载是否正常
    train_loader = get_dataloader(is_train=True)
    test_loader = get_dataloader(is_train=False)

    print(f"训练集批次数量：{len(train_loader)}")
    print(f"测试集图像数量：{len(test_loader)}")

    # 查看第一个训练批次的形状
    for noisy_batch, clean_batch in train_loader:
        print(f"带噪图批次形状：{noisy_batch.shape}")  # 应为 [batch_size, 1, patch_size, patch_size]
        print(f"无噪图批次形状：{clean_batch.shape}")
        break