# TC-SAM 快速开始指南

## 已实现的功能

✅ **Temporal Cycle-Consistency Learning**
- 前向跟踪：M̂t+k = T(M_det, I_t+k)
- 反向跟踪：M̃t = T(M̂t+k, I_t)
- Cycle-consistency loss: L_cyc = 1 - Dice(M_det, M̃t)

✅ **Memory-Guided Attention Regularization**
- Memory bank存储历史帧特征
- Cross-attention map提取
- Memory-guided loss: L_mem = ||M_det - Thresh(A_mem)||²

✅ **Occlusion-Aware Optimization**
- Occlusion head预测可见性分数v_t
- 动态loss加权: L_total = Σ_t v_t · (λ_cyc * L_cyc + λ_mem * L_mem) + L_cls

✅ **视频级弱监督学习**
- Multiple Instance Learning (MIL)分类损失
- 视频级标签支持

## 快速开始

### 1. 准备数据集

按照以下结构组织您的视频数据：

```
dataset/
    train.txt          # 每行一个视频名，如：video1
    val.txt
    test.txt
    videos/
        train/
            video1/
                frame_0001.png
                frame_0002.png
                frame_0003.png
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
```

### 2. 配置参数

编辑 `utils/config.py`，设置您的数据集路径：

```python
class Config:
    data_path = "./your_dataset_path/"  # 修改这里
    save_path = "./checkpoints/"
    ...
```

### 3. 开始训练

```bash
python train_tcsam.py \
    --modelname SAM \
    --task default \
    --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
    --use_tc_sam \
    --sequence_length 5 \
    --cycle_interval 5 \
    --lambda_cyc 1.0 \
    --lambda_mem 1.0 \
    --batch_size 1 \
    --base_lr 0.0001 \
    --keep_log
```

### 4. 监控训练

如果启用了`--keep_log`，可以使用TensorBoard查看训练过程：

```bash
tensorboard --logdir ./tensorboard/
```

## 关键参数

| 参数 | 说明 | 默认值 | 论文值 |
|------|------|--------|--------|
| `--sequence_length` | 视频序列长度 | 5 | 5-10 |
| `--cycle_interval` | Cycle-consistency帧间隔k | 5 | 5 |
| `--lambda_cyc` | Cycle loss权重 | 1.0 | 1.0 |
| `--lambda_mem` | Memory loss权重 | 1.0 | 1.0 |
| `--base_lr` | 学习率 | 0.0001 | 0.0001 |

## 输出文件

训练过程中会生成：
- 模型检查点：`checkpoints/TC-SAM_*.pth`
- TensorBoard日志：`tensorboard/TC-SAM_*/`
- 训练日志：控制台输出

## 代码文件说明

| 文件 | 功能 |
|------|------|
| `train_tcsam.py` | TC-SAM训练主脚本 |
| `utils/tc_sam_tracker.py` | Tracker、Memory Bank、Occlusion Head |
| `utils/loss_functions/tc_sam_loss.py` | 所有TC-SAM损失函数 |
| `utils/video_dataset.py` | 视频数据集加载器 |

## 注意事项

1. **Tracker实现**: 当前使用简化的optical flow tracker。如果有SAM 3官方实现，建议替换`utils/tc_sam_tracker.py`中的tracker。

2. **内存优化**: 如果遇到内存不足：
   ```bash
   --sequence_length 3  # 减小序列长度
   --batch_size 1       # 使用batch_size=1
   --low_image_size 256 # 减小图像尺寸
   ```

3. **特征提取**: 当前memory bank使用简化的特征提取。可以改进为使用SAM的image encoder特征。

## 实验建议

1. **消融实验**: 分别测试各个组件
   - 只用cycle loss: `--lambda_mem 0`
   - 只用memory loss: `--lambda_cyc 0`
   - 完整TC-SAM: `--lambda_cyc 1.0 --lambda_mem 1.0`

2. **超参数调优**: 
   - 尝试不同的`cycle_interval` (3, 5, 7, 10)
   - 调整loss权重比例

3. **对比实验**:
   - 单帧SAM: `python train.py` (不使用`--use_tc_sam`)
   - TC-SAM: `python train_tcsam.py --use_tc_sam`

## 故障排除

**问题**: ImportError
```bash
# 确保在项目根目录运行
cd E:\idea12\TC\MemSAM
python train_tcsam.py ...
```

**问题**: CUDA out of memory
```bash
# 减小batch size和sequence length
--batch_size 1 --sequence_length 3
```

**问题**: 找不到视频文件
- 检查数据集路径是否正确
- 确认视频文件夹名称与train.txt中的名称匹配
- 确认帧文件命名格式正确（frame_0001.png等）

## 下一步

1. 根据您的数据集调整`utils/video_dataset.py`
2. 如有SAM 3官方实现，替换tracker
3. 根据实验结果调整超参数
4. 实现Temporal Consistency Index (TCI)评估指标
