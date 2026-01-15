import numpy as np

class BEVConfig:
    """
    Advanced Config for W-BEVFusion 2.0 - Optimized for OSDaR23 Perception
    """
    # --- 空间分辨率 (超分辨率重构) ---
    VOXEL_SIZE = 0.1
    X_RANGE = (0.0, 102.4)
    Y_RANGE = (-25.6, 25.6)
    Z_RANGE = (-3.0, 2.0)

    # 1024 x 512 (均为 32 的倍数)
    GRID_W = int((X_RANGE[1] - X_RANGE[0]) / VOXEL_SIZE)
    GRID_H = int((Y_RANGE[1] - Y_RANGE[0]) / VOXEL_SIZE)

    # --- 细粒度类别定义 ---
    CLASS_NAMES = [
        'person', 'worker', 'constructionVehicle', 'signal', 
        'road_vehicle', 'rail_vehicle', 'obstacle', 'animal', 'bicycle'
    ]
    NUM_CLASSES = len(CLASS_NAMES)
    
    # --- 轨道几何增强 ---
    RAIL_MASK_THICKNESS = 12       # 配合 fillPoly 使用
    RAIL_GAUSSIAN_SIGMA = 2.0      # 增加边缘响应平滑度
    
    # --- 训练参数 (A100 48GB 适配) ---
    BATCH_SIZE = 2                 # 物理 Batch
    GRAD_ACCUM = 8                 # 累加后等效 Batch = 16
    LEARNING_RATE = 2e-4           # 初始学习率（提升以加快收敛）
    WARMUP_EPOCHS = 3              # 预热周期（缩短以更快进入主训练）
    NUM_EPOCHS = 60
    
    # 回归编码: [dx, dy, dz, log_w, log_l, log_h, sin, cos]
    BOX_CODE_SIZE = 8
    
    # 图像预处理
    IMG_SIZE = (1280, 720)
    IMG_MEAN = [0.485, 0.456, 0.406]
    IMG_STD = [0.229, 0.224, 0.225]
