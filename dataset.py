import os
import cv2
import numpy as np
import torch.utils.data


class Dataset(torch.utils.data.Dataset):
    def __init__(self, img_ids, img_dir, mask_dir, img_ext, mask_ext, num_classes, transform=None):
        self.img_ids = img_ids
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_ext = img_ext
        self.mask_ext = mask_ext
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        # ----------- 读取灰度图像并显式转为 (H, W, 1) ----------
        img_path = os.path.join(self.img_dir, img_id + self.img_ext)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # 读成 (H, W)
        if img is None:
            raise FileNotFoundError(f"图像读取失败: {img_path}")
        img = img[..., None]  # (H, W) → (H, W, 1)

        # ----------- 读取每个类别的 mask，堆叠成 (H, W, C) ----------
        mask_list = []
        for i in range(self.num_classes):
            mask_path = os.path.join(self.mask_dir, str(i), img_id + self.mask_ext)
            m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # (H, W)
            if m is None:
                raise FileNotFoundError(f"掩膜读取失败: {mask_path}")
            mask_list.append(m[..., None])  # (H, W, 1)
        mask = np.dstack(mask_list)  # → (H, W, C)

        # ----------- albumentations ----------
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        # ----------- 归一化并转为 CHW ----------
        img = img.astype('float32') / 255.0       # (H, W, 1)
        img = img.transpose(2, 0, 1)              # → (1, H, W)

        mask = mask.astype('float32') / 255.0     # (H, W, C)
        mask = mask.transpose(2, 0, 1)            # → (C, H, W)
        mask = (mask == mask.max(axis=0, keepdims=True)).astype(np.float32)
        return img, mask, {'img_id': img_id}