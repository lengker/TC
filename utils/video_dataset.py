"""
Video Dataset for TC-SAM
Supports video sequences for temporal consistency learning
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as F
from PIL import Image
import cv2
import json
from typing import Callable
try:
    from .dataset import correct_dims, random_click, fixed_click, JointTransform2D
except ImportError:
    from utils.dataset import correct_dims, random_click, fixed_click, JointTransform2D


class VideoSAMDataset(Dataset):
    """
    Video dataset for TC-SAM training
    Returns sequences of frames for temporal consistency learning
    
    Expected dataset structure:
    dataset_path/
        train.txt  (list of video names)
        val.txt
        test.txt
        videos/
            train/
                video1/
                    frame_0001.png
                    frame_0002.png
                    ...
            val/
                ...
        masks/
            train/
                video1/
                    frame_0001.png
                    frame_0002.png
                    ...
            val/
                ...
    """
    
    def __init__(self,
                 dataset_path: str,
                 split='train',
                 joint_transform: Callable = None,
                 img_size=1024,
                 prompt="click",
                 class_id=1,
                 sequence_length=5,  # Number of frames in sequence
                 cycle_interval=5,   # Interval for cycle-consistency (k frames)
                 one_hot_mask: bool = False) -> None:
        self.dataset_path = dataset_path
        self.one_hot_mask = one_hot_mask
        self.split = split
        self.img_size = img_size
        self.prompt = prompt
        self.class_id = class_id
        self.sequence_length = sequence_length
        self.cycle_interval = cycle_interval
        
        # Load video list
        id_list_file = os.path.join(dataset_path, '{0}.txt'.format(split))
        if os.path.exists(id_list_file):
            self.video_names = [name.strip() for name in open(id_list_file)]
        else:
            # If no split file, list all videos in videos directory
            videos_dir = os.path.join(dataset_path, 'videos', split)
            if os.path.exists(videos_dir):
                self.video_names = [d for d in os.listdir(videos_dir) 
                                   if os.path.isdir(os.path.join(videos_dir, d))]
            else:
                raise FileNotFoundError(f"Dataset split file or directory not found: {id_list_file} or {videos_dir}")
        
        # Build frame index: (video_idx, start_frame_idx)
        self.frame_indices = []
        for video_idx, video_name in enumerate(self.video_names):
            video_dir = os.path.join(dataset_path, 'videos', split, video_name)
            if os.path.exists(video_dir):
                frames = sorted([f for f in os.listdir(video_dir) 
                               if f.endswith(('.png', '.jpg', '.jpeg'))])
                # Create sequences with cycle interval
                for start_idx in range(0, len(frames) - sequence_length - cycle_interval + 1, 
                                      max(1, sequence_length // 2)):
                    self.frame_indices.append((video_idx, start_idx, video_name))
        
        if joint_transform:
            self.joint_transform = joint_transform
        else:
            to_tensor = T.ToTensor()
            self.joint_transform = lambda x, y: (to_tensor(x), to_tensor(y))
    
    def __len__(self):
        return len(self.frame_indices)
    
    def __getitem__(self, i):
        video_idx, start_idx, video_name = self.frame_indices[i]
        
        # Load sequence of frames
        images = []
        masks = []
        points = []
        point_labels = []
        
        video_dir = os.path.join(self.dataset_path, 'videos', self.split, video_name)
        mask_dir = os.path.join(self.dataset_path, 'masks', self.split, video_name)
        
        # Get frame filenames
        frame_files = sorted([f for f in os.listdir(video_dir) 
                             if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        # Load sequence frames
        for frame_offset in range(self.sequence_length):
            frame_idx = start_idx + frame_offset
            if frame_idx >= len(frame_files):
                frame_idx = len(frame_files) - 1  # Use last frame if out of range
            
            frame_file = frame_files[frame_idx]
            frame_base = os.path.splitext(frame_file)[0]
            
            # Load image and mask
            img_path = os.path.join(video_dir, frame_file)
            mask_path = os.path.join(mask_dir, frame_base + '.png')
            if not os.path.exists(mask_path):
                mask_path = os.path.join(mask_dir, frame_base + '.jpg')
            
            image = cv2.imread(img_path, cv2.IMREAD_COLOR)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None or mask is None:
                raise ValueError(f"Failed to load image or mask: {img_path} or {mask_path}")
            
            # Correct dimensions
            image, mask = correct_dims(image, mask)
            
            # Apply transforms (only to first frame for consistency, or apply to all)
            if frame_offset == 0:
                image, mask = self.joint_transform(image, mask)
            else:
                # For subsequent frames, apply same transform or identity
                image, mask = self.joint_transform(image, mask)
            
            images.append(image)
            masks.append(mask)
            
            # Generate point prompt for first frame
            if frame_offset == 0:
                if self.prompt == 'click':
                    if 'train' in self.split:
                        pt, pt_label = random_click(np.array(mask), self.class_id)
                    else:
                        pt, pt_label = fixed_click(np.array(mask), self.class_id)
                    points.append(pt)
                    point_labels.append(pt_label)
        
        # Stack frames: (T, C, H, W)
        images = torch.stack(images, dim=0)  # (T, C, H, W)
        masks = torch.stack(masks, dim=0)  # (T, 1, H, W) or (T, H, W)
        
        if len(masks.shape) == 3:
            masks = masks.unsqueeze(1)  # (T, 1, H, W)
        
        # Get cycle frame index (start_idx + cycle_interval)
        cycle_frame_idx = start_idx + self.cycle_interval
        if cycle_frame_idx >= len(frame_files):
            cycle_frame_idx = len(frame_files) - 1
        
        # Load cycle frame for cycle-consistency
        cycle_frame_file = frame_files[cycle_frame_idx]
        cycle_frame_base = os.path.splitext(cycle_frame_file)[0]
        cycle_img_path = os.path.join(video_dir, cycle_frame_file)
        cycle_mask_path = os.path.join(mask_dir, cycle_frame_base + '.png')
        if not os.path.exists(cycle_mask_path):
            cycle_mask_path = os.path.join(mask_dir, cycle_frame_base + '.jpg')
        
        cycle_image = cv2.imread(cycle_img_path, cv2.IMREAD_COLOR)
        cycle_mask = cv2.imread(cycle_mask_path, cv2.IMREAD_GRAYSCALE)
        
        if cycle_image is not None and cycle_mask is not None:
            cycle_image, cycle_mask = correct_dims(cycle_image, cycle_mask)
            cycle_image, cycle_mask = self.joint_transform(cycle_image, cycle_mask)
            if len(cycle_mask.shape) == 2:
                cycle_mask = cycle_mask.unsqueeze(0)
        else:
            # Use last frame if cycle frame not available
            cycle_image = images[-1]
            cycle_mask = masks[-1]
        
        # Video-level label (1 if any frame has polyp, 0 otherwise)
        video_label = 1 if masks.max() > 0.5 else 0
        
        return {
            'images': images,  # (T, C, H, W)
            'masks': masks,    # (T, 1, H, W)
            'points': points[0] if points else None,  # Point prompt from first frame
            'point_labels': point_labels[0] if point_labels else None,
            'image_name': video_name,
            'class_id': self.class_id,
            'cycle_image': cycle_image,  # Image for cycle-consistency
            'cycle_mask': cycle_mask,     # Mask for cycle-consistency
            'cycle_frame_idx': self.cycle_interval,  # Frame offset for cycle
            'video_label': video_label,   # Video-level label for MIL
        }
