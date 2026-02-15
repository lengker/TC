# SAM - Segment Anything Model

基于 [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) 的部署和使用框架。

本项目提供了SAM模型的基础部署和使用代码，您可以根据自己的数据集和需求进行修改。

## 安装

```bash
conda create --name sam python=3.10
conda activate sam
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## 下载预训练模型

下载 SAM 预训练模型：
- [ViT-B SAM model](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)

将模型放置在 `checkpoints/` 目录下。

## 数据集准备

### 数据集结构

准备您的数据集，建议结构如下：

```
dataset/
    train.txt          # 训练集图像文件名列表
    val.txt            # 验证集图像文件名列表
    test.txt           # 测试集图像文件名列表
    images/
        train/
            img1.png
            img2.png
            ...
        val/
            ...
        test/
            ...
    masks/
        train/
            img1.png   # 对应的mask
            img2.png
            ...
        val/
            ...
        test/
            ...
```

### 修改数据集加载

根据您的数据集结构，修改 `utils/dataset.py` 中的 `SAMDataset` 类。

## 配置

修改 `utils/config.py` 中的配置参数，包括：
- 数据集路径 (`data_path`)
- 模型保存路径 (`save_path`)
- 训练参数（batch_size, learning_rate, epochs等）

## 训练

```bash
python train.py \
    --modelname SAM \
    --task default \
    --sam_ckpt checkpoints/sam_vit_b_01ec64.pth \
    --batch_size 1 \
    --n_gpu 1 \
    --base_lr 0.0001 \
    --encoder_input_size 1024 \
    --low_image_size 256 \
    --point_numbers 1 \
    --keep_log
```

## 测试

编辑 `test.py`，修改模型路径和配置，然后运行：

```bash
python test.py
```

## 项目结构

```
SAM/
├── models/
│   ├── segment_anything/     # SAM模型核心代码
│   └── model_dict.py          # 模型加载
├── utils/
│   ├── config.py              # 配置文件
│   ├── dataset.py             # 数据集加载（需根据您的数据集修改）
│   ├── evaluate.py            # 评估函数
│   ├── generate_prompts.py    # 提示生成
│   ├── loss_functions/        # 损失函数
│   └── metrics.py             # 评估指标
├── train.py                   # 训练脚本
├── test.py                    # 测试脚本
└── README.md
```

## 自定义使用

1. **修改数据集加载**：编辑 `utils/dataset.py` 中的 `SAMDataset` 类，适配您的数据集格式
2. **修改配置**：编辑 `utils/config.py`，设置您的数据集路径和训练参数
3. **修改评估**：如需要，可以修改 `utils/evaluate.py` 中的评估函数

## 致谢

本项目基于 [SAM](https://github.com/facebookresearch/segment-anything)。感谢开源贡献！
