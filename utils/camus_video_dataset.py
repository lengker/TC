"""
CAMUS Video Dataset for TC-SAM
Loads CAMUS dataset processed by preprocess_camus.py
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as F
from PIL import Image
import cv2
from typing import Callable
try:
    from .dataset import correct_dims, random_click, fixed_click, JointTransform2D
except ImportError:
    from utils.dataset import correct_dims, random_click, fixed_click, JointTransform2D


class CAMUSVideoDataset(Dataset):
    """
    CAMUS Video dataset for TC-SAM training
    Loads .npy video files and .npz annotation files from preprocess_camus.py
    
    Expected dataset structure (after preprocessing):
    dataset_path/
        camus_train_filenames.txt  (list of video names like "patient0001_2CH")
        camus_val_filenames.txt
        camus_test_filenames.txt
        videos/
            train/
                patient0001_2CH.npy  # (3, T, H, W) video sequence
                patient0001_4CH.npy
                ...
            val/
                ...
        annotations/
            train/
                patient0001_2CH.npz  # Contains fnum_mask dict
                patient0001_4CH.npz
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
        
        # Load video list from CAMUS filename list
        # CAMUS generates: camus_train_filenames.txt, camus_val_filenames.txt, camus_test_filenames.txt
        id_list_file = os.path.join(dataset_path, f'camus_{split}_filenames.txt')
        if os.path.exists(id_list_file):
            # Read video names (format: "patient0001_2CH" or "patient0001_2CH.npy")
            self.video_names = []
            with open(id_list_file, 'r') as f:
                for line in f:
                    name = line.strip()
                    # Remove .npy extension if present
                    if name.endswith('.npy'):
                        name = name[:-4]
                    self.video_names.append(name)
        else:
            # Fallback: list all .npy files in videos directory
            videos_dir = os.path.join(dataset_path, 'videos', split)
            if os.path.exists(videos_dir):
                self.video_names = [os.path.splitext(f)[0] for f in os.listdir(videos_dir) 
                                   if f.endswith('.npy')]
            else:
                raise FileNotFoundError(f"Dataset split file or directory not found: {id_list_file} or {videos_dir}")
        
        # Build frame index: (video_idx, start_frame_idx)
        self.frame_indices = []
        for video_idx, video_name in enumerate(self.video_names):
            video_path = os.path.join(dataset_path, 'videos', split, f'{video_name}.npy')
            if os.path.exists(video_path):
                # Load video to get frame count
                video = np.load(video_path)  # (3, T, H, W)
                num_frames = video.shape[1]
                
                # Create sequences with cycle interval
                # Make sure we have enough frames for sequence + cycle frame
                max_start = max(0, num_frames - sequence_length - cycle_interval)
                for start_idx in range(0, max_start + 1, max(1, sequence_length // 2)):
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
        
        # Load video sequence (.npy file)
        video_path = os.path.join(self.dataset_path, 'videos', self.split, f'{video_name}.npy')
        video = np.load(video_path)  # (3, T, H, W)
        
        # Load annotations (.npz file)
        anno_path = os.path.join(self.dataset_path, 'annotations', self.split, f'{video_name}.npz')
        anno = np.load(anno_path, allow_pickle=True)
        # fnum_mask is stored as a dictionary in npz
        fnum_mask = anno['fnum_mask']
        if isinstance(fnum_mask, np.ndarray):
            fnum_mask = fnum_mask.item()  # Convert numpy array to dict
        # Now fnum_mask is a dict: {frame_idx_str: mask_array}
        
        num_frames = video.shape[1]
        images = []
        masks = []
        points = []
        point_labels = []
        
        # Load sequence frames
        for frame_offset in range(self.sequence_length):
            frame_idx = start_idx + frame_offset
            if frame_idx >= num_frames:
                frame_idx = num_frames - 1  # Use last frame if out of range
            
            # Extract frame from video: (3, H, W) -> (H, W, 3) for processing
            frame = video[:, frame_idx, :, :].transpose(1, 2, 0)  # (H, W, 3)
            frame = (frame * 255).astype(np.uint8)  # Convert to uint8 if normalized
            
            # Load mask from annotation dict
            frame_key = str(frame_idx)
            if frame_key in fnum_mask:
                mask = fnum_mask[frame_key].astype(np.uint8)
            else:
                # If frame not in dict, use zeros
                mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
            
            # Convert to binary mask (CAMUS may have multiple classes)
            # For LV segmentation, class_id=1
            if self.class_id is not None:
                mask = (mask == self.class_id).astype(np.uint8) * 255
            else:
                mask = (mask > 0).astype(np.uint8) * 255
            
            # Resize if needed
            if frame.shape[:2] != (self.img_size, self.img_size):
                frame = cv2.resize(frame, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
            
            # Correct dimensions
            frame, mask = correct_dims(frame, mask)
            
            # Apply transforms
            frame_tensor, mask_tensor = self.joint_transform(frame, mask)
            
            images.append(frame_tensor)
            masks.append(mask_tensor)
            
            # Generate point prompt for first frame
            if frame_offset == 0:
                if self.prompt == 'click':
                    mask_np = np.array(mask)
                    if 'train' in self.split:
                        pt, pt_label = random_click(mask_np, self.class_id if self.class_id else 1)
                    else:
                        pt, pt_label = fixed_click(mask_np, self.class_id if self.class_id else 1)
                    points.append(pt)
                    point_labels.append(pt_label)
        
        # Stack frames: (T, C, H, W)
        images = torch.stack(images, dim=0)  # (T, C, H, W)
        masks = torch.stack(masks, dim=0)  # (T, 1, H, W) or (T, H, W)
        
        if len(masks.shape) == 3:
            masks = masks.unsqueeze(1)  # (T, 1, H, W)
        
        # Get cycle frame index (start_idx + cycle_interval)
        cycle_frame_idx = start_idx + self.cycle_interval
        if cycle_frame_idx >= num_frames:
            cycle_frame_idx = num_frames - 1
        
        # Load cycle frame for cycle-consistency
        cycle_frame = video[:, cycle_frame_idx, :, :].transpose(1, 2, 0)  # (H, W, 3)
        cycle_frame = (cycle_frame * 255).astype(np.uint8)
        
        cycle_key = str(cycle_frame_idx)
        if cycle_key in fnum_mask:
            cycle_mask = fnum_mask[cycle_key].astype(np.uint8)
        else:
            cycle_mask = np.zeros((cycle_frame.shape[0], cycle_frame.shape[1]), dtype=np.uint8)
        
        # Convert to binary mask
        if self.class_id is not None:
            cycle_mask = (cycle_mask == self.class_id).astype(np.uint8) * 255
        else:
            cycle_mask = (cycle_mask > 0).astype(np.uint8) * 255
        
        # Resize if needed
        if cycle_frame.shape[:2] != (self.img_size, self.img_size):
            cycle_frame = cv2.resize(cycle_frame, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            cycle_mask = cv2.resize(cycle_mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        
        cycle_frame, cycle_mask = correct_dims(cycle_frame, cycle_mask)
        cycle_image, cycle_mask = self.joint_transform(cycle_frame, cycle_mask)
        
        if len(cycle_mask.shape) == 2:
            cycle_mask = cycle_mask.unsqueeze(0)
        
        # Video-level label (1 if any frame has polyp/LV, 0 otherwise)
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
