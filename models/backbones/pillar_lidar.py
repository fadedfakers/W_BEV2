import torch
import torch.nn as nn
from typing import List, Tuple
from configs.config import BEVConfig as cfg

class PillarEncoder(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels
        self.pfn = nn.Sequential(
            nn.Linear(in_channels + 6, 64),
            nn.BatchNorm1d(64, eps=1e-3),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_channels),
            nn.BatchNorm1d(out_channels, eps=1e-3),
            nn.ReLU(inplace=True)
        )

    def forward(self, points_list):
        B = len(points_list)
        if B == 0:
            return torch.zeros((B, self.out_channels, cfg.GRID_H, cfg.GRID_W)).to(points_list[0].device)

        device = points_list[0].device
        # 初始化 BEV Map (Float32)
        bev_map = torch.zeros((B, self.out_channels, cfg.GRID_H, cfg.GRID_W), device=device)
        
        for b_idx, points in enumerate(points_list):
            if points.shape[0] == 0:
                continue
                
            # 1. Coordinate to Grid Indices
            gx = ((points[:, 0] - cfg.X_RANGE[0]) / cfg.VOXEL_SIZE).long()
            gy = ((points[:, 1] - cfg.Y_RANGE[0]) / cfg.VOXEL_SIZE).long()
            
            # Filter valid indices
            mask = (gx >= 0) & (gx < cfg.GRID_W) & (gy >= 0) & (gy < cfg.GRID_H)
            points = points[mask]
            gx, gy = gx[mask], gy[mask]
            
            if points.shape[0] == 0:
                continue
                
            # 2. Augmented Features calculation
            # Local offsets to pillar center
            cx = gx.float() * cfg.VOXEL_SIZE + cfg.X_RANGE[0] + cfg.VOXEL_SIZE/2
            cy = gy.float() * cfg.VOXEL_SIZE + cfg.Y_RANGE[0] + cfg.VOXEL_SIZE/2
            dx = points[:, 0] - cx
            dy = points[:, 1] - cy
            
            # Augmented features: [x, y, z, i, dx, dy, dz=0, cx, cy, cz=0]
            aug_pts = torch.cat([points, dx.unsqueeze(1), dy.unsqueeze(1), 
                                torch.zeros_like(dx).unsqueeze(1),
                                cx.unsqueeze(1), cy.unsqueeze(1),
                                torch.zeros_like(dx).unsqueeze(1)], dim=1)
            
            # Forward Pass
            # 确保输入数据类型与权重一致
            feat = self.pfn(aug_pts.to(self.pfn[0].weight.dtype))
            feat = torch.clamp(feat, min=-100, max=100) 
            
            # === Vectorized Scatter Logic ===
            indices = gy * cfg.GRID_W + gx
            total_pillars = cfg.GRID_H * cfg.GRID_W
            
            # 使用高性能的 index_add_ (在 GPU 上极快)
            # 相比之前的循环处理，这里可以显著提升训练吞吐量
            pillar_feat = torch.zeros((total_pillars, self.out_channels), device=device, dtype=feat.dtype)
            pillar_counts = torch.zeros((total_pillars, 1), device=device, dtype=feat.dtype)
            
            pillar_feat.index_add_(0, indices, feat)
            ones = torch.ones((feat.shape[0], 1), device=device, dtype=feat.dtype)
            pillar_counts.index_add_(0, indices, ones)
            
            # Mean pooling per pillar
            pillar_feat = pillar_feat / (pillar_counts + 1e-6)
            
            # 一次性填回，避免 permute 开销
            bev_map[b_idx] = pillar_feat.view(cfg.GRID_H, cfg.GRID_W, self.out_channels).permute(2, 0, 1)
            
        return bev_map