# 空地行人重识别的共同证据学习

本目录实现 [共同证据学习方案](../Ours/共同证据学习方案.md)。基线沿用 Ours 的 CLIP ViT 视觉块、BNNeck 身份分类、PK 采样、双向 AG-ReID 协议以及 AdamW 和多步学习率调度。全局描述使用单 CLS token，训练采用方案中的soft-margin batch-hard Triplet。

## 运行

使用已有的 `reid` 环境，或安装本目录 `requirements.txt` 中的依赖。从仓库根目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n reid \
  python CommonEvidence/train.py
```

默认读取仓库中的 `checkpoints/ViT-B-16.pt` 和 `datasets/AG-ReID`。相对配置路径中的数据、权重和输出目录均以 `CommonEvidence/` 为基准。默认按空→地和地→空的平均 mAP 保存最佳权重到 `CommonEvidence/outputs/AGReID/model_best.pth`。评估可指定已有权重：

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n reid \
  python CommonEvidence/train.py --eval_only TEST.WEIGHT /path/to/model_best.pth
```

## 实现要点

- 每批执行一次在线随机擦除，并以视觉卷积的核大小和步长计算各 patch 的擦除面积比例。默认从第 6 个 epoch 启用校准。干净参考使用无梯度前向，擦除分支的校准梯度可回传至共享查询和视觉编码器。
- 局部 Triplet 默认按身份联合挖掘正负候选，正样本排除锚点自身。设 `EVIDENCE.LOCAL_CROSS_VIEW_ONLY True` 时，正负候选各自必须与锚点视角不同。分块枚举候选组合，选出每个锚点的最大加权违约，再对入选组合回传局部描述梯度。局部排序将支持度视作固定权重。锚点缺少符合条件的正样本或负样本时跳过其局部约束。
- 推理按两图的共同证据覆盖量融合局部与全局余弦分数，分别报告两个方向的 mAP、mINP 和 CMC。
- 默认设局部损失权重为 1.0、局部 Triplet 使用 soft-margin（`EVIDENCE.LOCAL_NO_MARGIN=True`）。设为 `False` 时使用固定间隔 `LOCAL_MARGIN`（默认 0.3）。可在 `configs/agreid.yml` 中修改，也可在命令尾部使用 `EVIDENCE.LOCAL_WEIGHT 0.5 EVIDENCE.LOCAL_NO_MARGIN False EVIDENCE.LOCAL_MARGIN 0.2` 覆盖。使用不同的 `OUTPUT_DIR` 可分别保存各次实验的日志和最佳权重。

## 全局 baseline 对比

默认 `EVIDENCE.ENABLED=True`。关闭后仅使用全局身份分类、全局 batch-hard Triplet 和全局余弦检索。两种模式使用相同的随机擦除增强。用独立的输出目录保存 baseline 权重：

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n reid \
  python CommonEvidence/train.py EVIDENCE.ENABLED False OUTPUT_DIR outputs/AGReID_baseline
```

评估时在同一命令中加上 `--eval_only`（放在配置覆盖项之前），并使用与训练一致的开关和输出目录。

## 支持度预热与直接校准

默认启用 `EVIDENCE.WARMUP_ENABLED`。前 `EVIDENCE.WARMUP_EPOCHS` 轮只训练全局分类和全局 Triplet，评估使用全局相似度。此后同时启用槽位多样性、支持度校准、局部 Triplet 和融合检索。关闭预热时，证据模块从第 1 轮启用。

使用干净图的槽位注意力对未被擦除的 patch 比例加权，得到连续保留目标。对实际擦除的样本，以带 logits 的二元交叉熵直接监督擦除图的槽位支持度。干净图的注意力用于构造目标，校准梯度回传到擦除分支的支持度头、共享查询及视觉编码器。校准损失的权重仍由 `CALIBRATION_WEIGHT` 控制。

设 `EVIDENCE.SEPARATE_CALIBRATION True` 启用独立校准擦除。主训练继续使用 `INPUT.RE_PROB`，校准图从同一批干净图独立采样，擦除概率由 `EVIDENCE.CALIBRATION_ERASE_PROB` 控制，默认 1.0。采样面积占比由 `CALIBRATION_ERASE_MIN_AREA` 和 `CALIBRATION_ERASE_MAX_AREA` 控制，默认 0.02 和 1/3。两路梯度分别回传并在同一次优化器更新中累积。默认关闭此开关，校准与主训练共用擦除图。

## 融合距离 Triplet

设 `EVIDENCE.USE_FUSED_TRIPLET True`，证据模块启用时用基于 `1 - S` 的融合距离 Triplet 取代全局和局部 Triplet。每个锚点在另一视角挖掘最远同身份与最近异身份样本。支持度仍由校准训练，融合排序对支持度停止梯度。预热及关闭证据模块时使用全局 Triplet。间隔模式沿用 `MODEL.NO_MARGIN` 和 `SOLVER.MARGIN`。

AG-ReID.v2 默认仅评估四个跨视角方向（AC、CA、AW、WA），按四项 mAP 的平均值选择最佳权重。
