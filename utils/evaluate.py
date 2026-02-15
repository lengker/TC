"""
Simplified evaluation functions for SAM
"""
import numpy as np
import torch
import torch.nn.functional as F
from utils.metrics import dice_coefficient, sespiou_coefficient2
from utils.generate_prompts import get_click_prompt
from hausdorff import hausdorff_distance


def eval_mask_slice(valloader, model, criterion, opt, args):
    """
    Evaluate model on slice level
    """
    model.eval()
    val_losses, mean_dice = 0, 0
    dices = np.zeros(opt.classes)
    hds = np.zeros(opt.classes)
    ious, accs, ses, sps = np.zeros(opt.classes), np.zeros(opt.classes), np.zeros(opt.classes), np.zeros(opt.classes)
    eval_number = 0
    
    with torch.no_grad():
        for batch_idx, (datapack) in enumerate(valloader):
            imgs = datapack['image'].to(dtype=torch.float32, device=opt.device)
            masks = datapack['label'].to(dtype=torch.float32, device=opt.device)
            
            pt = get_click_prompt(datapack, opt)
            
            pred = model(imgs, pt, None)
            val_loss = criterion(pred, masks)
            val_losses += val_loss.item()
            
            gt = masks.detach().cpu().numpy()
            if len(gt.shape) == 4:
                gt = gt[:, 0, :, :]
            
            predict = torch.sigmoid(pred['low_res_logits'])
            predict = predict.detach().cpu().numpy()
            if len(predict.shape) == 4:
                seg = predict[:, 0, :, :] > 0.5
            else:
                seg = predict > 0.5
            
            b, h, w = seg.shape
            for j in range(0, b):
                pred_i = np.zeros((1, h, w))
                pred_i[seg[j:j+1, :, :] == 1] = 255
                gt_i = np.zeros((1, h, w))
                gt_i[gt[j:j+1, :, :] == 1] = 255
                dice_i = dice_coefficient(pred_i, gt_i)
                dices[1] += dice_i
                iou, acc, se, sp = sespiou_coefficient2(pred_i, gt_i, all=False)
                ious[1] += iou
                accs[1] += acc
                ses[1] += se
                sps[1] += sp
                hds[1] += hausdorff_distance(pred_i[0, :, :], gt_i[0, :, :], distance="manhattan")
                del pred_i, gt_i
            eval_number = eval_number + b
    
    dices = dices / eval_number
    hds = hds / eval_number
    ious, accs, ses, sps = ious/eval_number, accs/eval_number, ses/eval_number, sps/eval_number
    val_losses = val_losses / (batch_idx + 1)
    mean_dice = np.mean(dices[1:])
    mean_hdis = np.mean(hds[1:])
    mean_iou, mean_acc, mean_se, mean_sp = np.mean(ious[1:]), np.mean(accs[1:]), np.mean(ses[1:]), np.mean(sps[1:])
    
    if opt.mode == "train":
        return dices, mean_dice, mean_hdis, val_losses
    else:
        # Return format compatible with test.py
        return mean_dice, mean_iou, mean_hdis, 0.0, np.array([mean_dice]), np.array([mean_iou]), np.array([mean_hdis]), np.array([0.0])


def get_eval(valloader, model, criterion, opt, args):
    """
    Main evaluation function
    """
    if opt.eval_mode == "mask_slice":
        return eval_mask_slice(valloader, model, criterion, opt, args)
    else:
        # Default to mask_slice evaluation
        return eval_mask_slice(valloader, model, criterion, opt, args)
