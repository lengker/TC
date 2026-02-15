# TC-SAM: Temporal Consistency as Supervision for Weakly-Supervised Video Polyp Segmentation

本实现基于您的论文方法，将TC-SAM集成到SAM部署框架中。

## 核心方法

TC-SAM包含三个主要组件：

1. **Temporal Cycle-Consistency Learning (L_cyc)**
   - 使用SAM 3 tracker进行前向和反向传播
   - 通过cycle-consistency约束确保时间一致性
   - L_cyc = 1 - Dice(M_det, M_tilde)

2. **Memory-Guided Attention Regularization (L_mem)**
   - 利用SAM 3的memory bank存储高质量特征
   - 通过cross-attention map指导检测器
   - L_mem = ||M_det - Thresh(A_mem)||²

3. **Occlusion-Aware Optimization**
   - 使用SAM 3的occlusion head预测可见性分数
   - 动态调整loss权重，防止遮挡时的错误传播
   - L_total = Σ_t v_t · (λ_cyc * L_cyc + λ_mem * L_mem) + L_cls

## 文件结构

```
MemSAM/
├── utils/
│   ├── tc_sam_tracker.py          # TC-SAM tracker模块（模拟SAM 3功能）
│   ├── video_dataset.py            # 视频数据集加载器
│   └── loss_functions/
│       └── tc_sam_loss.py          # TC-SAM损失函数
├── train_tcsam.py                  # TC-SAM训练脚本
└── train.py                        # 原始SAM训练脚本（单帧）
```

## 数据集准备

### 视频数据集结构

```
dataset/
    train.txt          # 视频名称列表（每行一个视频名）
    val.txt
    test.txt
    videos/
        train/
            video1/
                frame_0001.png
                frame_0002.png
                ...
            video2/
                ...
        val/
            ...
    masks/
        train/
            video1/
                frame_0001.png
                frame_0002.png
                ...
            video2/
                ...
        val/
            ...
```

### train.txt 格式示例

```
video1
video2
video3
...
```

## 训练TC-SAM

### 基本训练命令

```bash
python train_tcsam.py \
    --modelname SAM \
    --task default \
    --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
    --batch_size 1 \
    --n_gpu 1 \
    --base_lr 0.0001 \
    --encoder_input_size 1024 \
    --low_image_size 256 \
    --use_tc_sam \
    --sequence_length 5 \
    --cycle_interval 5 \
    --lambda_cyc 1.0 \
    --lambda_mem 1.0 \
    --keep_log
```

### 参数说明

- `--use_tc_sam`: 启用TC-SAM方法（必需）
- `--sequence_length`: 视频序列长度（默认5帧）
- `--cycle_interval`: Cycle-consistency的帧间隔k（默认5帧）
- `--lambda_cyc`: Cycle-consistency loss权重（默认1.0）
- `--lambda_mem`: Memory-guided attention loss权重（默认1.0）
- `--point_numbers`: 点提示数量（默认1）
- `--disable_point_prompt`: 禁用点提示（可选）

### 训练单帧SAM（对比实验）

```bash
python train.py \
    --modelname SAM \
    --task default \
    --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
    --batch_size 1 \
    --base_lr 0.0001 \
    --keep_log
```

## 代码说明

### 1. TC-SAM Tracker (`utils/tc_sam_tracker.py`)

实现了三个核心模块：
- `OpticalFlowTracker`: 模拟SAM 3的tracker功能
- `MemoryBank`: 存储和检索历史帧特征
- `OcclusionHead`: 预测遮挡/可见性分数

**注意**: 当前实现是简化版本。如果有SAM 3的官方实现，建议替换为真实的SAM 3 tracker。

### 2. TC-SAM Loss (`utils/loss_functions/tc_sam_loss.py`)

实现了三个损失函数：
- `CycleConsistencyLoss`: 时间循环一致性损失
- `MemoryGuidedAttentionLoss`: 记忆引导注意力损失
- `ClassificationLoss`: 视频级分类损失（MIL）

### 3. 视频数据集 (`utils/video_dataset.py`)

`VideoSAMDataset`类支持：
- 加载视频序列
- 自动生成cycle-consistency所需的帧对
- 返回视频级标签用于弱监督学习

## 实验设置

### 推荐超参数

根据论文设置：
- `sequence_length`: 5-10帧
- `cycle_interval`: 5帧（论文中的k）
- `lambda_cyc`: 1.0
- `lambda_mem`: 1.0
- `base_lr`: 0.0001
- `batch_size`: 1（视频序列较大）

### 评估指标

训练过程中会输出：
- Dice coefficient
- IoU
- Hausdorff Distance
- Temporal Consistency Index (TCI) - 需要在评估代码中实现

## 注意事项

1. **SAM 3 Tracker**: 当前实现使用简化的optical flow tracker。如果有SAM 3官方实现，请替换`utils/tc_sam_tracker.py`中的tracker。

2. **内存使用**: 视频序列训练需要更多内存，建议：
   - 减小`sequence_length`
   - 减小`batch_size`
   - 使用梯度累积

3. **数据集格式**: 确保视频帧按顺序命名（如frame_0001.png, frame_0002.png），以便正确加载序列。

## 故障排除

### 问题1: 内存不足
- 减小`sequence_length`和`batch_size`
- 使用`--low_image_size 256`减小图像尺寸

### 问题2: 找不到视频文件
- 检查数据集路径是否正确
- 确认视频文件夹结构符合要求
- 检查train.txt中的视频名称是否正确

### 问题3: Loss为NaN
- 减小学习率
- 检查数据是否正常加载
- 添加梯度裁剪

## 引用

如果使用本代码，请引用您的论文：

```bibtex
@article{your_paper,
  title={TC-SAM: Temporal Consistency as Supervision for Weakly-Supervised Video Polyp Segmentation with SAM 3},
  author={Your Name},
  journal={Your Journal},
  year={2025}
}
```
