import torch
import torch.nn as nn
from typing import Dict
import numpy as np
from configs.config import BEVConfig as cfg

class BEVMultiHead(nn.Module):
    def __init__(self, in_channels: int = 256, num_classes: int = cfg.NUM_CLASSES):
        super().__init__()
        
        # 1. 检测分支 (Heatmap + Box)
        self.det_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        self.cls_head = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        self.reg_head = nn.Conv2d(in_channels, cfg.BOX_CODE_SIZE, kernel_size=1)

        # 2. 轨道分割分支
        self.seg_head = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1)
        )

        # --- 专家规范：Focal Loss 偏置初始化 ---
        # 初始化为 -2.19，使 sigmoid(x) 初始输出约为 0.1
        # 这能确保模型在面对海量背景样本时，初始预测为“无”，避免 Loss 爆炸
        self.cls_head.bias.data.fill_(-1.10) 

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        det_feats = self.det_conv(x)
        return {
            'cls_pred': self.cls_head(det_feats),
            'box_pred': self.reg_head(det_feats),
            'mask_pred': self.seg_head(x)
        }
