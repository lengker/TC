"""
TC-SAM Loss Functions
Implements Temporal Cycle-Consistency Loss, Memory-Guided Attention Loss, and Occlusion-Aware Weighting
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_coefficient(pred, target, smooth=1e-5):
    """
    Compute Dice coefficient
    
    Args:
        pred: (B, 1, H, W) predicted mask
        target: (B, 1, H, W) target mask
        
    Returns:
        dice: scalar dice coefficient
    """
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean()


class CycleConsistencyLoss(nn.Module):
    """
    Temporal Cycle-Consistency Loss
    L_cyc = 1 - Dice(M_det, M_tilde)
    where M_tilde is the reconstructed mask after forward and backward tracking
    """
    def __init__(self):
        super(CycleConsistencyLoss, self).__init__()
        
    def forward(self, initial_mask, reconstructed_mask):
        """
        Args:
            initial_mask: (B, 1, H, W) initial detector prediction
            reconstructed_mask: (B, 1, H, W) mask after cycle (forward + backward tracking)
            
        Returns:
            loss: cycle-consistency loss
        """
        # Ensure masks are in [0, 1] range
        initial_mask = torch.sigmoid(initial_mask) if initial_mask.max() > 1 else initial_mask
        reconstructed_mask = torch.sigmoid(reconstructed_mask) if reconstructed_mask.max() > 1 else reconstructed_mask
        
        dice = dice_coefficient(initial_mask, reconstructed_mask)
        loss = 1.0 - dice
        return loss


class MemoryGuidedAttentionLoss(nn.Module):
    """
    Memory-Guided Attention Regularization Loss
    L_mem = ||M_det - Thresh(A_mem)||²
    """
    def __init__(self, threshold=0.5):
        super(MemoryGuidedAttentionLoss, self).__init__()
        self.threshold = threshold
        
    def forward(self, detector_mask, memory_attention):
        """
        Args:
            detector_mask: (B, 1, H, W) detector prediction
            memory_attention: (B, 1, H, W) memory-guided attention map
            
        Returns:
            loss: memory-guided attention loss
        """
        # Threshold attention map
        attention_thresh = (memory_attention > self.threshold).float()
        
        # Resize to match detector mask size
        if attention_thresh.shape[2:] != detector_mask.shape[2:]:
            attention_thresh = F.interpolate(
                attention_thresh, 
                size=detector_mask.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        # Ensure masks are in [0, 1] range
        detector_mask = torch.sigmoid(detector_mask) if detector_mask.max() > 1 else detector_mask
        
        # L2 loss
        loss = F.mse_loss(detector_mask, attention_thresh)
        return loss


class ClassificationLoss(nn.Module):
    """
    Multiple Instance Learning (MIL) Classification Loss
    For video-level weak supervision
    """
    def __init__(self):
        super(ClassificationLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        
    def forward(self, frame_predictions, video_label):
        """
        Args:
            frame_predictions: (B, T, 1, H, W) predictions for T frames
            video_label: (B,) video-level label (0 or 1)
            
        Returns:
            loss: classification loss
        """
        # Aggregate frame predictions to video-level prediction
        # Max pooling over frames and spatial dimensions
        B, T = frame_predictions.shape[0], frame_predictions.shape[1]
        
        # Flatten spatial dimensions
        frame_pred_flat = frame_predictions.view(B, T, -1)  # (B, T, H*W)
        
        # Max over spatial and temporal dimensions
        video_pred = frame_pred_flat.max(dim=2)[0].max(dim=1)[0]  # (B,)
        
        # Convert to logits if needed
        if video_pred.min() >= 0 and video_pred.max() <= 1:
            # Apply inverse sigmoid (logit)
            video_pred = torch.log(video_pred / (1 - video_pred + 1e-8) + 1e-8)
        
        # Binary classification loss
        video_label = video_label.float()
        loss = self.bce(video_pred, video_label)
        return loss


class TCSAMLoss(nn.Module):
    """
    Complete TC-SAM Loss combining all components with occlusion-aware weighting
    L_total = Σ_t v_t · (λ_cyc * L_cyc + λ_mem * L_mem) + L_cls
    """
    def __init__(self, lambda_cyc=1.0, lambda_mem=1.0, pos_weight=None):
        super(TCSAMLoss, self).__init__()
        self.lambda_cyc = lambda_cyc
        self.lambda_mem = lambda_mem
        
        self.cycle_loss = CycleConsistencyLoss()
        self.memory_loss = MemoryGuidedAttentionLoss()
        self.cls_loss = ClassificationLoss()
        
        # Standard segmentation loss (Dice + BCE)
        if pos_weight is None:
            pos_weight = torch.ones([1]) * 2
        self.seg_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
    def forward(self, predictions, targets, cycle_info=None, memory_info=None, 
                occlusion_scores=None, video_labels=None):
        """
        Args:
            predictions: dict with 'low_res_logits' key, shape (B, 1, H, W) or (B, T, 1, H, W)
            targets: (B, 1, H, W) or (B, T, 1, H, W) target masks
            cycle_info: dict with 'initial_mask' and 'reconstructed_mask' for cycle loss
            memory_info: dict with 'memory_attention' for memory loss
            occlusion_scores: (B, T) or (B,) visibility scores for occlusion-aware weighting
            video_labels: (B,) video-level labels for classification loss
            
        Returns:
            total_loss: combined loss
            loss_dict: dictionary with individual loss components
        """
        loss_dict = {}
        
        # Handle temporal dimension
        if len(predictions['low_res_logits'].shape) == 5:  # (B, T, 1, H, W)
            B, T = predictions['low_res_logits'].shape[0], predictions['low_res_logits'].shape[1]
            pred_flat = predictions['low_res_logits'].view(-1, 1, 
                                                          predictions['low_res_logits'].shape[3],
                                                          predictions['low_res_logits'].shape[4])
            target_flat = targets.view(-1, 1, targets.shape[3], targets.shape[4])
        else:  # (B, 1, H, W)
            pred_flat = predictions['low_res_logits']
            target_flat = targets
            T = 1
        
        # Standard segmentation loss
        seg_loss = self.seg_loss(pred_flat, target_flat)
        loss_dict['seg_loss'] = seg_loss
        
        total_loss = seg_loss
        
        # Cycle-consistency loss with occlusion-aware weighting
        # According to paper: L_total = Σ_t v_t · (λ_cyc * L_cyc + λ_mem * L_mem) + L_cls
        # Cycle loss is computed once (for frame 0), so we use v_0 for weighting
        if cycle_info is not None:
            initial_mask = cycle_info['initial_mask']
            reconstructed_mask = cycle_info['reconstructed_mask']
            cycle_loss = self.cycle_loss(initial_mask, reconstructed_mask)
            loss_dict['cycle_loss'] = cycle_loss
            
            # Apply occlusion-aware weighting: use v_0 (first frame's visibility)
            if occlusion_scores is not None:
                if isinstance(occlusion_scores, torch.Tensor):
                    if len(occlusion_scores.shape) == 1:
                        # (B,) or (T,) - use first frame's score
                        v_0 = occlusion_scores[0] if len(occlusion_scores) > 0 else occlusion_scores.mean()
                    else:
                        # (B, T) - use first frame
                        v_0 = occlusion_scores[:, 0] if occlusion_scores.shape[1] > 0 else occlusion_scores.mean(dim=1)
                else:
                    # List of tensors - use first one
                    v_0 = occlusion_scores[0] if len(occlusion_scores) > 0 else torch.tensor(1.0, device=cycle_loss.device)
                weighted_cycle_loss = v_0 * self.lambda_cyc * cycle_loss
            else:
                weighted_cycle_loss = self.lambda_cyc * cycle_loss
            
            total_loss = total_loss + weighted_cycle_loss
            loss_dict['weighted_cycle_loss'] = weighted_cycle_loss
        
        # Memory-guided attention loss with occlusion-aware weighting
        # Use v_0 (first frame's visibility) for memory loss as well
        if memory_info is not None:
            detector_mask = memory_info['detector_mask']
            memory_attention = memory_info['memory_attention']
            memory_loss = self.memory_loss(detector_mask, memory_attention)
            loss_dict['memory_loss'] = memory_loss
            
            # Apply occlusion-aware weighting: use v_0
            if occlusion_scores is not None:
                if isinstance(occlusion_scores, torch.Tensor):
                    if len(occlusion_scores.shape) == 1:
                        v_0 = occlusion_scores[0] if len(occlusion_scores) > 0 else occlusion_scores.mean()
                    else:
                        v_0 = occlusion_scores[:, 0] if occlusion_scores.shape[1] > 0 else occlusion_scores.mean(dim=1)
                else:
                    v_0 = occlusion_scores[0] if len(occlusion_scores) > 0 else torch.tensor(1.0, device=memory_loss.device)
                weighted_memory_loss = v_0 * self.lambda_mem * memory_loss
            else:
                weighted_memory_loss = self.lambda_mem * memory_loss
            
            total_loss = total_loss + weighted_memory_loss
            loss_dict['weighted_memory_loss'] = weighted_memory_loss
        
        # Classification loss (for video-level weak supervision)
        if video_labels is not None and len(predictions['low_res_logits'].shape) == 5:
            cls_loss = self.cls_loss(predictions['low_res_logits'], video_labels)
            loss_dict['cls_loss'] = cls_loss
            total_loss = total_loss + cls_loss
        
        loss_dict['total_loss'] = total_loss
        return total_loss, loss_dict
