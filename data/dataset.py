import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import os
import open3d as o3d
import raillabel
from configs.config import BEVConfig as cfg
from data.transforms import SynchronizedBEVAug

class BEVMultiTaskDataset(Dataset):
    def __init__(self, data_root='/root/autodl-tmp/FOD/data', split='train'):
        self.data_root = data_root
        self.split = split
        
        # 扫描场景 (过滤掉隐藏文件夹)
        all_scenes = sorted([
            d for d in os.listdir(data_root) 
            if os.path.isdir(os.path.join(data_root, d)) and not d.startswith('.')
        ])
        split_idx = int(len(all_scenes) * 0.8)
        self.scenes = all_scenes[:split_idx] if split == 'train' else all_scenes[split_idx:]
        
        # 实例化同步增强器 (仅在训练集开启)
        self.augmentor = SynchronizedBEVAug() if split == 'train' else None
        
        self.samples = []
        self._collect_samples()

    def _collect_samples(self):
        print(f"Scanning scenes for {self.split} split...")
        for scene_id in self.scenes:
            scene_dir = os.path.join(self.data_root, scene_id)
            json_path = os.path.join(scene_dir, f"{scene_id}_labels.json")
            if not os.path.exists(json_path): continue
            
            try:
                scene = raillabel.load(json_path)
            except Exception: continue

            lidar_dir, rgb_dir = os.path.join(scene_dir, "lidar"), os.path.join(scene_dir, "rgb_center")
            if not os.path.exists(lidar_dir) or not os.path.exists(rgb_dir): continue
            
            pcd_all, img_all = sorted(os.listdir(lidar_dir)), sorted(os.listdir(rgb_dir))
            for frame_id, frame in scene.frames.items():
                fid_int = int(frame_id)
                prefix = f"{fid_int:03d}_"
                pcd_f = next((f for f in pcd_all if f.startswith(prefix)), None)
                img_f = next((f for f in img_all if f.startswith(prefix)), None)
                if pcd_f and img_f:
                    self.samples.append({
                        'pcd_path': os.path.join(lidar_dir, pcd_f),
                        'img_path': os.path.join(rgb_dir, img_f),
                        'frame': frame,
                        'scene': scene
                    })
        print(f"✅ Loaded {len(self.samples)} valid frames for {self.split}.")

    def draw_umich_gaussian(self, heatmap, center, radius, k=1):
        diameter = 2 * radius + 1
        gaussian = cv2.getGaussianKernel(diameter, sigma=diameter/6)
        gaussian = np.outer(gaussian, gaussian)
        gaussian = gaussian / (gaussian.max() + 1e-6)
        x, y = int(center[0]), int(center[1])
        h, w = heatmap.shape
        left, right = min(x, radius), min(w - x, radius + 1)
        top, bottom = min(y, radius), min(h - y, radius + 1)
        if min(right, bottom) <= 0: return
        np.maximum(heatmap[y-top:y+bottom, x-left:x+right], 
                   gaussian[radius-top:radius+bottom, radius-left:radius+right] * k, 
                   out=heatmap[y-top:y+bottom, x-left:x+right])

    def __getitem__(self, idx):
        item = self.samples[idx]
        
        # 1. 加载点云并进行极限清洗
        try:
            pcd = o3d.io.read_point_cloud(item['pcd_path'])
            points = np.asarray(pcd.points) # 默认是 float64
            
            # 核心修复：在转换 float32 之前，先过滤掉超出物理范围的点
            # OSDaR23 的有效范围通常在 [-500, 500] 米以内
            valid_mask = (np.abs(points) < 500.0).all(axis=1)
            points = points[valid_mask]
            
            if len(points) == 0:
                points = np.zeros((1, 3), dtype=np.float64)
            
            # 二次过滤：NaN/Inf 检查
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) == 0:
                points = np.zeros((1, 3), dtype=np.float64)
                
            # 现在安全地转换为 float32
            points = points.astype(np.float32)
            
        except Exception:
            points = np.zeros((1, 3), dtype=np.float32)
        
        if points.shape[1] == 3:
            points = np.hstack([points, np.ones((points.shape[0], 1))])
        
        img = cv2.imread(item['img_path'])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, cfg.IMG_SIZE)
        
        # 2. 收集所有几何标注 (World Coords)
        obj_geometries = [] # [{'center', 'size', 'cls_id'}]
        track_geometries = [] # [np.array(N, 2)]
        
        for ann in item['frame'].annotations.values():
            obj = item['scene'].objects[ann.object_id]
            cls_name = obj.type.lower()
            
            if 'track' in cls_name:
                pts_world = None
                if hasattr(ann, 'points'):
                    pts_world = np.array([[p.x, p.y] for p in ann.points])
                elif hasattr(ann, 'point_indices') and len(ann.point_indices) > 0:
                    pts_world = points[ann.point_indices, :2]
                if pts_world is not None: track_geometries.append(pts_world)
                continue

            if cls_name in cfg.CLASS_NAMES:
                cls_id = cfg.CLASS_NAMES.index(cls_name)
                center_world = None
                if hasattr(ann, 'point_indices') and len(ann.point_indices) > 0:
                    center_world = np.mean(points[ann.point_indices, :2], axis=0)
                elif hasattr(ann, 'pos'):
                    cx = ann.pos.x if hasattr(ann.pos, 'x') else ann.pos[0]
                    cy = ann.pos.y if hasattr(ann.pos, 'y') else ann.pos[1]
                    center_world = np.array([cx, cy])
                
                if center_world is not None and hasattr(ann, 'size'):
                    sx = ann.size.x if hasattr(ann.size, 'x') else ann.size[0]
                    sy = ann.size.y if hasattr(ann.size, 'y') else ann.size[1]
                    obj_geometries.append({'center': center_world, 'size': np.array([sx, sy]), 'cls_id': cls_id})

        # 3. 应用同步增强
        if self.augmentor:
            points, obj_geometries, track_geometries = self.augmentor(points, obj_geometries, track_geometries)

        # 4. 栅格化绘制 (基于增强后的几何数据)
        hm = np.zeros((cfg.NUM_CLASSES, cfg.GRID_H, cfg.GRID_W), dtype=np.float32)
        reg = np.zeros((2, cfg.GRID_H, cfg.GRID_W), dtype=np.float32) 
        wh = np.zeros((2, cfg.GRID_H, cfg.GRID_W), dtype=np.float32)
        rail_mask = np.zeros((cfg.GRID_H, cfg.GRID_W), dtype=np.float32)

        # 绘制轨道
        for pts_world in track_geometries:
            pts_grid = ((pts_world - np.array([cfg.X_RANGE[0], cfg.Y_RANGE[0]])) / cfg.VOXEL_SIZE).astype(np.int32)
            if len(pts_grid) > 1:
                cv2.fillPoly(rail_mask, [pts_grid], 1.0)

        # 绘制物体（同时收集 GT boxes 用于评估）
        gt_boxes_list = []
        for obj in obj_geometries:
            # 终极安全检查：确保所有几何数据有效
            if not (np.isfinite(obj['center']).all() and np.isfinite(obj['size']).all()):
                continue
            if obj['size'][0] <= 0 or obj['size'][1] <= 0:
                continue
                
            gx = (obj['center'][0] - cfg.X_RANGE[0]) / cfg.VOXEL_SIZE
            gy = (obj['center'][1] - cfg.Y_RANGE[0]) / cfg.VOXEL_SIZE
            if 0 <= gx < cfg.GRID_W and 0 <= gy < cfg.GRID_H:
                ctx, cty = int(gx), int(gy)
                self.draw_umich_gaussian(hm[obj['cls_id']], (ctx, cty), radius=3)
                reg[:, cty, ctx] = [gx - ctx, gy - cty]
                wh[:, cty, ctx] = [np.log(max(obj['size'][0], 1e-3)), np.log(max(obj['size'][1], 1e-3))]
                
                # 收集 GT box: [x, y, w, l] in grid coordinates
                gt_boxes_list.append([gx, gy, obj['size'][0]/cfg.VOXEL_SIZE, obj['size'][1]/cfg.VOXEL_SIZE])

        # 5. 后处理
        rail_mask = cv2.GaussianBlur(rail_mask, (7, 7), cfg.RAIL_GAUSSIAN_SIGMA)
        img_tensor = (torch.from_numpy(img).permute(2, 0, 1).float()/255.0 - \
                      torch.tensor(cfg.IMG_MEAN).view(3,1,1)) / torch.tensor(cfg.IMG_STD).view(3,1,1)
        
        # 转换 GT boxes 为 tensor
        gt_boxes = torch.tensor(gt_boxes_list, dtype=torch.float32) if gt_boxes_list else torch.zeros((0, 4), dtype=torch.float32)
        
        return img_tensor, torch.from_numpy(points).float(), {
            'hm': torch.from_numpy(hm),
            'reg': torch.from_numpy(reg),
            'wh': torch.from_numpy(wh),
            'mask': torch.from_numpy(rail_mask).unsqueeze(0),
            'masks': torch.from_numpy(rail_mask),  # 为评估脚本添加（不带 unsqueeze）
            'boxes': gt_boxes  # 为评估脚本添加 GT boxes
        }

    def __len__(self): return len(self.samples)
    @staticmethod
    def collate_fn(batch): return torch.stack([b[0] for b in batch]), [b[1] for b in batch], [b[2] for b in batch]
