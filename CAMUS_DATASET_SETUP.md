# CAMUS数据集配置指南

## 1. 数据集预处理

使用 `preprocess_camus.py` 处理CAMUS数据集：

```bash
python utils/preprocess_camus.py \
    -i /path/to/CAMUS_public/database_nifti \
    -o /path/to/camus_processed \
    -f /path/to/split_file.json  # 可选，如果不提供则随机划分
```

### 输出结构

预处理后会生成以下结构：

```
camus_processed/
├── camus_train_filenames.txt    # 训练集视频列表
├── camus_val_filenames.txt      # 验证集视频列表
├── camus_test_filenames.txt     # 测试集视频列表
├── videos/
│   ├── train/
│   │   ├── patient0001_2CH.npy  # (3, T, H, W) 视频序列
│   │   ├── patient0001_4CH.npy
│   │   └── ...
│   ├── val/
│   │   └── ...
│   └── test/
│       └── ...
└── annotations/
    ├── train/
    │   ├── patient0001_2CH.npz  # 包含 fnum_mask 字典
    │   ├── patient0001_4CH.npz
    │   └── ...
    ├── val/
    │   └── ...
    └── test/
        └── ...
```

## 2. 配置文件设置

编辑 `utils/config.py`，设置数据集路径：

```python
class Config:
    # Dataset paths
    data_path = "/path/to/camus_processed/"  # CAMUS预处理后的路径
    save_path = "./checkpoints/"
    result_path = "./result/"
    tensorboard_path = "./tensorboard/"
    
    # Training parameters
    train_split = "train"  # 对应 camus_train_filenames.txt
    val_split = "val"      # 对应 camus_val_filenames.txt
    test_split = "test"    # 对应 camus_test_filenames.txt
    
    # ... 其他参数保持不变
```

## 3. 训练命令

使用CAMUS数据集训练TC-SAM：

```bash
python train_tcsam.py \
    --modelname SAM \
    --task default \
    --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
    --use_tc_sam \
    --dataset_type camus \
    --sequence_length 5 \
    --cycle_interval 5 \
    --lambda_cyc 1.0 \
    --lambda_mem 1.0 \
    --batch_size 1 \
    --base_lr 0.0001 \
    --encoder_input_size 1024 \
    --keep_log
```

### 关键参数说明

- `--dataset_type camus`: 使用CAMUS数据集加载器（.npy/.npz格式）
- `--sequence_length 5`: 每个序列的帧数
- `--cycle_interval 5`: Cycle-consistency的帧间隔（k）
- `--lambda_cyc 1.0`: Cycle loss权重
- `--lambda_mem 1.0`: Memory loss权重

## 4. 数据集格式说明

### 视频文件 (.npy)
- 形状: `(3, T, H, W)` - RGB通道，时间，高度，宽度
- 值范围: 通常归一化到 [0, 1] 或 [0, 255]
- 示例: `patient0001_2CH.npy`

### 标注文件 (.npz)
- 包含键: `fnum_mask` (字典)
- `fnum_mask`: `{frame_idx_str: mask_array}`
  - Key: 帧索引字符串 (如 "0", "1", "2")
  - Value: 该帧的mask数组 (H, W)
- 示例: `patient0001_2CH.npz`

### 文件名列表 (.txt)
- 格式: 每行一个视频名（不含.npy扩展名）
- 示例:
  ```
  patient0001_2CH
  patient0001_4CH
  patient0002_2CH
  ...
  ```

## 5. 注意事项

1. **类别ID**: CAMUS数据集中，LV (Left Ventricle) 的类别ID是1
   - 代码中已设置 `class_id=1`
   - 如果需要分割其他类别，修改 `class_id` 参数

2. **图像尺寸**: 
   - CAMUS预处理默认resize到 (256, 256)
   - 训练时会resize到 `encoder_input_size` (默认1024)
   - 确保内存足够

3. **序列长度**: 
   - `sequence_length` 应该小于视频总帧数
   - 如果视频太短，会自动使用最后几帧

4. **Cycle间隔**: 
   - `cycle_interval` 应该小于视频总帧数
   - 确保 `start_idx + sequence_length + cycle_interval <= num_frames`

## 6. 验证数据集加载

可以运行以下代码验证数据集是否正确加载：

```python
from utils.camus_video_dataset import CAMUSVideoDataset
from utils.config import get_config

opt = get_config('default')
dataset = CAMUSVideoDataset(
    dataset_path=opt.data_path,
    split='train',
    img_size=1024,
    sequence_length=5,
    cycle_interval=5
)

# 检查第一个样本
sample = dataset[0]
print(f"Images shape: {sample['images'].shape}")  # (T, C, H, W)
print(f"Masks shape: {sample['masks'].shape}")    # (T, 1, H, W)
print(f"Video name: {sample['image_name']}")
print(f"Video label: {sample['video_label']}")
```

## 7. 故障排除

### 问题1: 找不到文件名列表
**错误**: `FileNotFoundError: Dataset split file or directory not found`

**解决**: 确保 `camus_train_filenames.txt` 等文件存在于 `data_path` 目录

### 问题2: 视频文件不存在
**错误**: `FileNotFoundError: .../videos/train/xxx.npy`

**解决**: 检查视频文件是否在正确的位置，文件名是否匹配

### 问题3: 标注文件格式错误
**错误**: `KeyError: 'fnum_mask'`

**解决**: 确保.npz文件包含 `fnum_mask` 键，格式正确

### 问题4: 内存不足
**错误**: `CUDA out of memory`

**解决**: 
- 减小 `batch_size` (默认1)
- 减小 `sequence_length`
- 减小 `encoder_input_size` (如512或256)
