import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class WBEVLoss(nn.Module):
    def __init__(self, alpha=2, beta=4):
        super().__init__()
        self.alpha, self.beta = alpha, beta
        self.register_buffer('iou_mean', torch.tensor(0.5))

    def focal_loss(self, pred, gt):
        """
        极致稳定版本的 Focal Loss（工业级实现）。
        核心策略：
        1. 逐元素 clamp 防止 log(0) 和 pow 溢出
        2. 分别归一化正负样本损失
        3. 多层数值检查
        """
        # Step 1: Sigmoid + 安全钳制
        pred = torch.sigmoid(pred).clamp(min=1e-7, max=1-1e-7)
        
        pos_mask = gt.eq(1).float()
        neg_mask = gt.lt(1).float()
        
        num_pos = pos_mask.sum()
        
        # Step 2: 分别计算正负样本损失（避免大数乘法）
        if num_pos > 0:
            # 正样本：-log(p) * (1-p)^alpha
            pos_weight = torch.pow(1 - pred, self.alpha).clamp(max=1e3)  # 防止 pow 溢出
            pos_loss = -torch.log(pred) * pos_weight * pos_mask
            pos_loss = pos_loss.sum() / num_pos.clamp(min=1.0)
        else:
            pos_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        
        # 负样本：-log(1-p) * p^alpha * (1-gt)^beta
        neg_weight = torch.pow(pred, self.alpha).clamp(max=1e3) * torch.pow(1 - gt, self.beta).clamp(max=1e3)
        neg_loss = -torch.log(1 - pred) * neg_weight * neg_mask
        
        # 负样本归一化：除以负样本数（而不是正样本数）
        num_neg = neg_mask.sum().clamp(min=1.0)
        neg_loss = neg_loss.sum() / num_neg
        
        # Step 3: 平衡组合（正负样本同等重要）
        total_loss = pos_loss + neg_loss * 0.25  # 降低负样本权重，避免主导 loss
        
        # Step 4: 终极安全检查
        if not torch.isfinite(total_loss):
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        return total_loss.clamp(max=100.0)  # 限制最大值，防止单个 batch 爆炸

    def wiou_v3_loss(self, pred_boxes, gt_boxes, iou):
        """
        WIoU v3 Loss with extreme numerical stability.
        """
        dist = torch.pow(pred_boxes[:, :2] - gt_boxes[:, :2], 2).sum(dim=1).clamp(max=1e5)
        r_wiou = torch.exp(torch.clamp(dist / 10000.0, max=5.0))
        
        beta = (1.0 - iou.detach()) / (1.0 - self.iou_mean + 1e-6)
        beta = torch.clamp(beta, min=0.1, max=3.0)  # 收紧范围
        non_monotonic_factor = beta / (1.9 * torch.pow(3.0, beta - 1.9) + 1e-6)
        non_monotonic_factor = non_monotonic_factor.clamp(max=10.0)  # 新增保护
        
        if self.training:
            self.iou_mean = 0.9 * self.iou_mean + 0.1 * iou.detach().mean()
        
        loss = (non_monotonic_factor * r_wiou * (1.0 - iou)).mean()
        return loss.clamp(max=10.0)  # 限制最大值

    def forward(self, preds, targets):
        device = preds['cls_pred'].device
        hm_gt = torch.stack([t['hm'] for t in targets]).to(device)
        reg_gt = torch.stack([t['reg'] for t in targets]).to(device)
        wh_gt = torch.stack([t['wh'] for t in targets]).to(device)
        mask_gt = torch.stack([t['mask'] for t in targets]).to(device)

        l_cls = self.focal_loss(preds['cls_pred'], hm_gt)
        mask = (hm_gt.max(dim=1, keepdim=True)[0] > 0.99).float()
        pos_mask = mask.bool().squeeze(1)
        
        if pos_mask.any():
            B, _, H, W = hm_gt.shape
            grid_y, grid_x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
            p_dxdy_all = preds['box_pred'][:, :2].permute(0, 2, 3, 1)
            p_wh_all = torch.exp(torch.clamp(preds['box_pred'][:, 3:5], max=5.0)).permute(0, 2, 3, 1)
            g_reg_all = reg_gt.permute(0, 2, 3, 1)
            g_wh_all = torch.exp(torch.clamp(wh_gt, max=5.0)).permute(0, 2, 3, 1)  # 新增 clamp 保护
            p_dxdy, p_wh = p_dxdy_all[pos_mask], p_wh_all[pos_mask]
            g_reg, g_wh = g_reg_all[pos_mask], g_wh_all[pos_mask]
            curr_grid_x, curr_grid_y = grid_x.expand(B, -1, -1)[pos_mask], grid_y.expand(B, -1, -1)[pos_mask]
            p_boxes = torch.stack([curr_grid_x + p_dxdy[:, 0], curr_grid_y + p_dxdy[:, 1], p_wh[:, 0], p_wh[:, 1]], dim=1)
            g_boxes = torch.stack([curr_grid_x + g_reg[:, 0], curr_grid_y + g_reg[:, 1], g_wh[:, 0], g_wh[:, 1]], dim=1)
            
            inter = (torch.min(p_boxes[:, 0]+p_boxes[:, 2]/2, g_boxes[:, 0]+g_boxes[:, 2]/2) - 
                     torch.max(p_boxes[:, 0]-p_boxes[:, 2]/2, g_boxes[:, 0]-g_boxes[:, 2]/2)).clamp(0) * \
                    (torch.min(p_boxes[:, 1]+p_boxes[:, 3]/2, g_boxes[:, 1]+g_boxes[:, 3]/2) - 
                     torch.max(p_boxes[:, 1]-p_boxes[:, 3]/2, g_boxes[:, 1]-g_boxes[:, 3]/2)).clamp(0)
            union = p_boxes[:, 2]*p_boxes[:, 3] + g_boxes[:, 2]*g_boxes[:, 3] - inter + 1e-6
            iou = inter / union
            l_reg = self.wiou_v3_loss(p_boxes, g_boxes, iou)
            l_off = F.l1_loss(p_dxdy, g_reg)
        else:
            l_reg = torch.tensor(0.0, device=device)
            l_off = torch.tensor(0.0, device=device)

        l_seg = F.binary_cross_entropy_with_logits(preds['mask_pred'], mask_gt)
        
        # 确保所有损失分量非负
        l_cls = torch.abs(l_cls)
        l_reg = torch.abs(l_reg)
        l_off = torch.abs(l_off)
        l_seg = torch.abs(l_seg)
        
        # 调整权重：提升分类权重，降低回归权重
        total_loss = l_cls * 1.0 + l_reg * 1.0 + l_off * 0.5 + l_seg * 2.0
        
        # 极限安全保护
        if not torch.isfinite(total_loss):
            safe_loss = (preds['cls_pred'].sum() + preds['box_pred'].sum()) * 0.0
            return {'loss': safe_loss, 'l_cls': l_cls, 'l_reg': l_reg, 'l_off': l_off, 'l_seg': l_seg}
        
        return {'loss': total_loss, 'l_cls': l_cls, 'l_reg': l_reg, 'l_off': l_off, 'l_seg': l_seg}
