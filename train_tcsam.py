"""
TC-SAM Training Script
Implements Temporal Consistency as Supervision for Weakly-Supervised Video Polyp Segmentation
"""
import os
import argparse
from easydict import EasyDict
import torch
from torch import nn
from torch.utils.data import DataLoader
import torch.optim as optim
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import time
import random
from utils.config import get_config
from utils.evaluate import get_eval
from models.model_dict import get_model
from utils.video_dataset import VideoSAMDataset, JointTransform2D
from utils.camus_video_dataset import CAMUSVideoDataset
from utils.loss_functions.sam_loss import get_criterion
from utils.generate_prompts import get_click_prompt
from utils.tc_sam_tracker import TCSAMTracker
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description='TC-SAM Training')
    parser.add_argument('--modelname', default='SAM', type=str, help='Model name: SAM or TC-SAM')
    parser.add_argument('--encoder_input_size', type=int, default=1024, help='Image size for encoder')
    parser.add_argument('--low_image_size', type=int, default=256, help='Image embedding size')
    parser.add_argument('--task', default='default', help='Task or dataset name')
    parser.add_argument('--vit_name', type=str, default='vit_b', help='ViT model name')
    parser.add_argument('--sam_ckpt', type=str, default='checkpoints/sam_vit_b_01ec64.pth', 
                       help='Pretrained SAM checkpoint')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size per GPU')
    parser.add_argument('--n_gpu', type=int, default=1, help='Number of GPUs')
    parser.add_argument('--base_lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--warmup', action="store_true", help='Enable learning rate warmup')
    parser.add_argument('--warmup_period', type=int, default=250, help='Warmup iterations')
    parser.add_argument('--keep_log', action="store_true", help='Keep training logs')
    parser.add_argument('--point_numbers', type=int, default=1, help='Number of point prompts')
    parser.add_argument('--disable_point_prompt', action="store_true", help='Disable point prompt')
    
    # TC-SAM specific parameters
    parser.add_argument('--sequence_length', type=int, default=5, help='Number of frames in sequence')
    parser.add_argument('--cycle_interval', type=int, default=5, help='Frame interval for cycle-consistency (k)')
    parser.add_argument('--lambda_cyc', type=float, default=1.0, help='Weight for cycle-consistency loss')
    parser.add_argument('--lambda_mem', type=float, default=1.0, help='Weight for memory-guided attention loss')
    parser.add_argument('--use_tc_sam', action="store_true", help='Use TC-SAM method')
    
    args = parser.parse_args()
    print(args)

    opt = get_config(args.task)
    device = torch.device(opt.device)
    
    if args.keep_log:
        logtimestr = time.strftime('%m%d%H%M')
        boardpath = opt.tensorboard_path + (args.modelname if not args.use_tc_sam else 'TC-SAM') + opt.save_path_code + logtimestr
        if not os.path.isdir(boardpath):
            os.makedirs(boardpath)
        TensorWriter = SummaryWriter(boardpath)

    # Set random seed
    seed_value = 1234
    np.random.seed(seed_value)
    random.seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Build model
    model = get_model(args.modelname, args=args, opt=opt)
    opt.batch_size = args.batch_size * args.n_gpu

    # Initialize TC-SAM tracker if using TC-SAM
    if args.use_tc_sam:
        tracker = TCSAMTracker(feature_dim=256, memory_size=10)
        tracker.to(device)
        tracker.eval()  # Tracker is frozen (teacher)
        for param in tracker.parameters():
            param.requires_grad = False
    else:
        tracker = None

    # Data transforms
    tf_train = JointTransform2D(img_size=args.encoder_input_size, crop=opt.crop, p_flip=0.0, 
                               p_rota=0.5, p_scale=0.5, p_contr=0.5, p_gama=0.5, 
                               color_jitter_params=None, long_mask=True)
    tf_val = JointTransform2D(img_size=args.encoder_input_size, crop=opt.crop, p_flip=0, 
                             color_jitter_params=None, long_mask=True)
    
    # Datasets
    if args.use_tc_sam:
        if args.dataset_type == 'camus':
            # Use CAMUS dataset loader (for .npy/.npz format)
            train_dataset = CAMUSVideoDataset(opt.data_path, opt.train_split, tf_train, 
                                             img_size=args.encoder_input_size,
                                             prompt='click' if not args.disable_point_prompt else None,
                                             class_id=1, sequence_length=args.sequence_length,
                                             cycle_interval=args.cycle_interval)
            val_dataset = CAMUSVideoDataset(opt.data_path, opt.val_split, tf_val,
                                           img_size=args.encoder_input_size,
                                           prompt='click' if not args.disable_point_prompt else None,
                                           class_id=1, sequence_length=args.sequence_length,
                                           cycle_interval=args.cycle_interval)
        else:
            # Use standard video dataset loader (for frame-based format)
            train_dataset = VideoSAMDataset(opt.data_path, opt.train_split, tf_train, 
                                           img_size=args.encoder_input_size,
                                           prompt='click' if not args.disable_point_prompt else None,
                                           class_id=1, sequence_length=args.sequence_length,
                                           cycle_interval=args.cycle_interval)
            val_dataset = VideoSAMDataset(opt.data_path, opt.val_split, tf_val,
                                         img_size=args.encoder_input_size,
                                         prompt='click' if not args.disable_point_prompt else None,
                                         class_id=1, sequence_length=args.sequence_length,
                                         cycle_interval=args.cycle_interval)
    else:
        from utils.dataset import SAMDataset
        train_dataset = SAMDataset(opt.data_path, opt.train_split, tf_train, 
                                   img_size=args.encoder_input_size,
                                   prompt='click' if not args.disable_point_prompt else None, 
                                   class_id=1)
        val_dataset = SAMDataset(opt.data_path, opt.val_split, tf_val,
                                img_size=args.encoder_input_size,
                                prompt='click' if not args.disable_point_prompt else None, 
                                class_id=1)
    
    trainloader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True, 
                            num_workers=8, pin_memory=True)
    valloader = DataLoader(val_dataset, batch_size=opt.batch_size, shuffle=False, 
                          num_workers=8, pin_memory=True)

    model.to(device)
    if opt.pre_trained:
        checkpoint = torch.load(opt.load_path)
        new_state_dict = {}
        for k, v in checkpoint.items():
            if k[:7] == 'module.':
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
        
    if args.n_gpu > 1:
        model = nn.DataParallel(model)

    # Optimizer
    if args.warmup:
        b_lr = args.base_lr / args.warmup_period
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                                     lr=b_lr, betas=(0.9, 0.999), weight_decay=0.1)
    else:
        b_lr = args.base_lr
        optimizer = optim.Adam(model.parameters(), lr=args.base_lr, betas=(0.9, 0.999), 
                              eps=1e-08, weight_decay=0, amsgrad=False)

    # Loss function
    if args.use_tc_sam:
        criterion = get_criterion(modelname='TC-SAM', opt=opt)
        # Update loss weights
        criterion.lambda_cyc = args.lambda_cyc
        criterion.lambda_mem = args.lambda_mem
    else:
        criterion = get_criterion(modelname='SAM', opt=opt)

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total_params: {}".format(pytorch_total_params))

    # Training loop
    iter_num = 0
    max_iterations = opt.epochs * len(trainloader)
    best_dice, loss_log, dice_log = 0.0, np.zeros(opt.epochs+1), np.zeros(opt.epochs+1)
    
    for epoch in range(opt.epochs):
        model.train()
        train_losses = 0
        
        for batch_idx, (datapack) in enumerate(trainloader):
            if args.use_tc_sam:
                # Video sequence data
                imgs = datapack['images'].to(dtype=torch.float32, device=opt.device)  # (B, T, C, H, W)
                masks = datapack['masks'].to(dtype=torch.float32, device=opt.device)  # (B, T, 1, H, W)
                cycle_img = datapack['cycle_image'].to(dtype=torch.float32, device=opt.device)  # (B, C, H, W)
                cycle_mask = datapack['cycle_mask'].to(dtype=torch.float32, device=opt.device)  # (B, 1, H, W)
                video_labels = datapack['video_label'].to(device=opt.device)  # (B,)
                
                B, T = imgs.shape[0], imgs.shape[1]
                
                # Get point prompt from first frame
                if args.disable_point_prompt:
                    pt = None
                else:
                    pt = get_click_prompt({'pt': datapack['points'], 
                                          'p_label': datapack['point_labels']}, opt)
                
                # Forward pass for all frames
                predictions = []
                initial_mask = None
                reconstructed_mask = None
                memory_attention = None
                occlusion_scores = []
                
                # Extract features for all frames first (for memory and occlusion)
                frame_features = []
                for t in range(T):
                    frame_img = imgs[:, t]  # (B, C, H, W)
                    # Get image features for each frame
                    pred_with_features = model(frame_img, pt if t == 0 else None, None, return_features=True)
                    frame_features.append(pred_with_features['image_embeddings'])
                
                for t in range(T):
                    frame_img = imgs[:, t]  # (B, C, H, W)
                    frame_mask = masks[:, t]  # (B, 1, H, W)
                    image_features = frame_features[t]  # (B, C, H, W)
                    
                    # Predict mask for frame t
                    pred = model(frame_img, pt if t == 0 else None, None)
                    predictions.append(pred['low_res_logits'])
                    
                    # For cycle-consistency: use first frame and cycle frame
                    if t == 0:
                        initial_mask = pred['low_res_logits']
                        
                        # Forward tracking: initial_mask -> cycle_frame
                        with torch.no_grad():
                            tracked_mask_forward = tracker.track_forward(
                                torch.sigmoid(initial_mask), frame_img, cycle_img
                            )
                            
                            # Backward tracking: tracked_mask -> back to initial frame
                            tracked_mask_backward = tracker.track_backward(
                                tracked_mask_forward, cycle_img, frame_img
                            )
                            reconstructed_mask = tracked_mask_backward
                    
                    # Memory-guided attention (use features from image encoder)
                    if t == 0:
                        with torch.no_grad():
                            # Global average pooling to get feature vector
                            # image_features shape: (B, 256, 64, 64) for SAM
                            features = F.adaptive_avg_pool2d(image_features, (1, 1))  # (B, 256, 1, 1)
                            features = features.squeeze(-1).squeeze(-1)  # (B, 256)
                            
                            # Update memory bank with real image features
                            tracker.update_memory(features, torch.sigmoid(initial_mask))
                            
                            # Get memory attention using real features
                            memory_attention = tracker.get_memory_attention(features)
                    
                    # Predict occlusion for each frame (as per paper: v_t for each frame t)
                    with torch.no_grad():
                        occlusion_score = tracker.predict_occlusion(image_features)
                        occlusion_scores.append(occlusion_score.squeeze())
                
                # Stack predictions: (B, T, 1, H, W)
                pred_stacked = torch.stack(predictions, dim=1)
                
                # Prepare loss inputs
                cycle_info = {
                    'initial_mask': initial_mask,
                    'reconstructed_mask': reconstructed_mask
                } if initial_mask is not None and reconstructed_mask is not None else None
                
                memory_info = {
                    'detector_mask': initial_mask,
                    'memory_attention': memory_attention
                } if initial_mask is not None and memory_attention is not None else None
                
                occlusion_scores_tensor = torch.stack(occlusion_scores) if occlusion_scores else None
                
                # Compute loss
                pred_dict = {'low_res_logits': pred_stacked}
                total_loss, loss_dict = criterion(
                    pred_dict, masks, cycle_info, memory_info, 
                    occlusion_scores_tensor, video_labels
                )
                
            else:
                # Single frame training (original SAM)
                imgs = datapack['image'].to(dtype=torch.float32, device=opt.device)
                masks = datapack['label'].to(dtype=torch.float32, device=opt.device)
                
                if args.disable_point_prompt:
                    pt = None
                else:
                    pt = get_click_prompt(datapack, opt)
                
                pred = model(imgs, pt, None)
                masks = masks.unsqueeze(1)
                total_loss = criterion(pred, masks)
                loss_dict = {'total_loss': total_loss}
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            train_losses += total_loss.item()
            
            # Print loss components
            if args.use_tc_sam and batch_idx % 10 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}, Total Loss: {total_loss.item():.4f}")
                for key, value in loss_dict.items():
                    if isinstance(value, torch.Tensor):
                        print(f"  {key}: {value.item():.4f}")
            
            # Learning rate adjustment
            if args.warmup and iter_num < args.warmup_period:
                lr_ = args.base_lr * ((iter_num + 1) / args.warmup_period)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_
            else:
                if args.warmup:
                    shift_iter = iter_num - args.warmup_period
                    assert shift_iter >= 0, f'Shift iter is {shift_iter}, smaller than zero'
                    lr_ = args.base_lr * (1.0 - shift_iter / max_iterations) ** 0.9
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr_
            iter_num = iter_num + 1

        # Log training progress
        print('epoch [{}/{}], train loss:{:.4f}'.format(epoch, opt.epochs, train_losses / (batch_idx + 1)))
        if args.keep_log:
            TensorWriter.add_scalar('train_loss', train_losses / (batch_idx + 1), epoch)
            TensorWriter.add_scalar('learning rate', optimizer.state_dict()['param_groups'][0]['lr'], epoch)
            if args.use_tc_sam:
                for key, value in loss_dict.items():
                    if isinstance(value, torch.Tensor):
                        TensorWriter.add_scalar(f'train_{key}', value.item(), epoch)
            loss_log[epoch] = train_losses / (batch_idx + 1)

        # Evaluation
        if epoch % opt.eval_freq == 0:
            model.eval()
            dices, mean_dice, _, val_losses = get_eval(valloader, model, criterion=criterion, opt=opt, args=args)
            print('epoch [{}/{}], val loss:{:.4f}'.format(epoch, opt.epochs, val_losses))
            print('epoch [{}/{}], val dice:{:.4f}'.format(epoch, opt.epochs, mean_dice))
            if args.keep_log:
                TensorWriter.add_scalar('val_loss', val_losses, epoch)
                TensorWriter.add_scalar('dices', mean_dice, epoch)
                dice_log[epoch] = mean_dice
            if mean_dice > best_dice:
                best_dice = mean_dice
                timestr = time.strftime('%m%d%H%M')
                if not os.path.isdir(opt.save_path):
                    os.makedirs(opt.save_path)
                model_name = 'TC-SAM' if args.use_tc_sam else args.modelname
                save_path = opt.save_path + model_name + opt.save_path_code + '%s' % timestr + '_' + str(epoch) + '_' + str(best_dice)
                torch.save(model.state_dict(), save_path + ".pth", _use_new_zipfile_serialization=False)
        
        if epoch % opt.save_freq == 0 or epoch == (opt.epochs-1):
            if not os.path.isdir(opt.save_path):
                os.makedirs(opt.save_path)
            model_name = 'TC-SAM' if args.use_tc_sam else args.modelname
            save_path = opt.save_path + model_name + opt.save_path_code + '_' + str(epoch)
            torch.save(model.state_dict(), save_path + ".pth", _use_new_zipfile_serialization=False)


if __name__ == '__main__':
    main()
