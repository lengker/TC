"""
Simplified dataset loader for SAM
You can modify this according to your own dataset structure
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


def correct_dims(*images):
    """Correct image dimensions"""
    corr_images = []
    for img in images:
        if len(img.shape) == 2:
            corr_images.append(np.expand_dims(img, axis=2))
        else:
            corr_images.append(img)
    if len(corr_images) == 1:
        return corr_images[0]
    else:
        return corr_images


def random_click(mask, class_id=1):
    """Generate random click prompt from mask"""
    indices = np.argwhere(mask == class_id)
    indices[:, [0, 1]] = indices[:, [1, 0]]  # swap to (x, y)
    point_label = 1
    if len(indices) == 0:
        point_label = 0
        indices = np.argwhere(mask != class_id)
        indices[:, [0, 1]] = indices[:, [1, 0]]
    pt = indices[np.random.randint(len(indices))]
    return pt[np.newaxis, :], [point_label]


def fixed_click(mask, class_id=1):
    """Generate fixed click prompt from mask (center of object)"""
    indices = np.argwhere(mask == class_id)
    indices[:, [0, 1]] = indices[:, [1, 0]]  # swap to (x, y)
    point_label = 1
    if len(indices) == 0:
        point_label = 0
        indices = np.argwhere(mask != class_id)
        indices[:, [0, 1]] = indices[:, [1, 0]]
    pt = indices[len(indices) // 2]
    return pt[np.newaxis, :], [point_label]


class JointTransform2D:
    """
    Data augmentation for image and mask
    """
    def __init__(self,
                 img_size=1024,
                 crop=None,
                 p_flip=0.0,
                 p_rota=0.0,
                 p_scale=0.0,
                 p_contr=0.0,
                 p_gama=0.0,
                 color_jitter_params=None,
                 long_mask=False):
        self.crop = crop
        self.p_flip = p_flip
        self.p_rota = p_rota
        self.p_scale = p_scale
        self.p_gama = p_gama
        self.p_contr = p_contr
        self.img_size = img_size
        self.color_jitter_params = color_jitter_params
        if color_jitter_params:
            self.color_tf = T.ColorJitter(*color_jitter_params)
        self.long_mask = long_mask

    def __call__(self, image, mask):
        image = image.astype(np.uint8)
        # Gamma enhancement
        if np.random.rand() < self.p_gama:
            c = 1
            g = np.random.randint(10, 25) / 10.0
            image = (np.power(image / 255, 1.0 / g) / c) * 255
            image = image.astype(np.uint8)
        
        # Convert to PIL
        image, mask = F.to_pil_image(image), F.to_pil_image(mask)
        
        # Random crop
        if self.crop:
            i, j, h, w = T.RandomCrop.get_params(image, self.crop)
            image, mask = F.crop(image, i, j, h, w), F.crop(mask, i, j, h, w)
        
        # Random horizontal flip
        if np.random.rand() < self.p_flip:
            image, mask = F.hflip(image), F.hflip(mask)
        
        # Random rotation
        if np.random.rand() < self.p_rota:
            angle = T.RandomRotation.get_params((-30, 30))
            image, mask = F.rotate(image, angle), F.rotate(mask, angle)
        
        # Random scale
        if np.random.rand() < self.p_scale:
            scale = np.random.uniform(1, 1.3)
            new_h, new_w = int(self.img_size * scale), int(self.img_size * scale)
            image = F.resize(image, (new_h, new_w), F.InterpolationMode.BILINEAR)
            mask = F.resize(mask, (new_h, new_w), F.InterpolationMode.NEAREST)
            i, j, h, w = T.RandomCrop.get_params(image, (self.img_size, self.img_size))
            image, mask = F.crop(image, i, j, h, w), F.crop(mask, i, j, h, w)
        
        # Random contrast
        if np.random.rand() < self.p_contr:
            contr_tf = T.ColorJitter(contrast=(0.8, 2.0))
            image = contr_tf(image)
        
        # Color jitter
        if self.color_jitter_params:
            image = self.color_tf(image)
        
        # Resize to target size
        image = F.resize(image, (self.img_size, self.img_size), F.InterpolationMode.BILINEAR)
        mask = F.resize(mask, (self.img_size, self.img_size), F.InterpolationMode.NEAREST)
        
        # Convert to tensor
        image = F.to_tensor(image)
        if not self.long_mask:
            mask = F.to_tensor(mask)
        else:
            mask = torch.from_numpy(np.array(mask)).long()
        
        return image, mask


class SAMDataset(Dataset):
    """
    Basic dataset for SAM training
    Modify this class according to your dataset structure
    
    Expected dataset structure:
    dataset_path/
        train.txt  (list of image filenames)
        val.txt
        test.txt
        images/
            img1.png
            img2.png
            ...
        masks/
            img1.png
            img2.png
            ...
    """
    
    def __init__(self,
                 dataset_path: str,
                 split='train',
                 joint_transform: Callable = None,
                 img_size=1024,
                 prompt="click",
                 class_id=1,
                 one_hot_mask: bool = False) -> None:
        self.dataset_path = dataset_path
        self.one_hot_mask = one_hot_mask
        self.split = split
        self.img_size = img_size
        self.prompt = prompt
        self.class_id = class_id
        
        # Load image list
        id_list_file = os.path.join(dataset_path, '{0}.txt'.format(split))
        if os.path.exists(id_list_file):
            self.ids = [id_.strip() for id_ in open(id_list_file)]
        else:
            # If no split file, list all images in images directory
            images_dir = os.path.join(dataset_path, 'images', split)
            if os.path.exists(images_dir):
                self.ids = [f for f in os.listdir(images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
            else:
                raise FileNotFoundError(f"Dataset split file or directory not found: {id_list_file} or {images_dir}")
        
        if joint_transform:
            self.joint_transform = joint_transform
        else:
            to_tensor = T.ToTensor()
            self.joint_transform = lambda x, y: (to_tensor(x), to_tensor(y))
    
    def __len__(self):
        return len(self.ids)
    
    def __getitem__(self, i):
        filename = self.ids[i]
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            filename_base = os.path.splitext(filename)[0]
        else:
            filename_base = filename
        
        # Load image and mask
        img_path = os.path.join(self.dataset_path, 'images', self.split, filename_base + '.png')
        if not os.path.exists(img_path):
            img_path = os.path.join(self.dataset_path, 'images', self.split, filename_base + '.jpg')
        
        mask_path = os.path.join(self.dataset_path, 'masks', self.split, filename_base + '.png')
        if not os.path.exists(mask_path):
            mask_path = os.path.join(self.dataset_path, 'masks', self.split, filename_base + '.jpg')
        
        # Read image and mask
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE if self.img_size == 1 else cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if image is None or mask is None:
            raise ValueError(f"Failed to load image or mask: {img_path} or {mask_path}")
        
        # Correct dimensions
        image, mask = correct_dims(image, mask)
        
        # Apply transforms
        if self.joint_transform:
            image, mask = self.joint_transform(image, mask)
        
        # Generate point prompt
        if self.prompt == 'click':
            if 'train' in self.split:
                pt, point_label = random_click(np.array(mask), self.class_id)
            else:
                pt, point_label = fixed_click(np.array(mask), self.class_id)
            point_labels = np.array(point_label)
        else:
            pt = None
            point_labels = None
        
        # Prepare mask
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)
        
        return {
            'image': image,
            'label': mask,
            'p_label': point_labels,
            'pt': pt,
            'image_name': filename,
            'class_id': self.class_id,
        }
