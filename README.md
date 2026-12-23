# imageseg-rgb-d

Indoor RGB-D semantic segmentation. It implements RedNet, a residual encoder-decoder that fuses color and depth, and trains it on the SUN RGB-D dataset.

## Overview

RedNet runs two ResNet branches, one for RGB and one for depth. Depth features are added into the RGB stream after the stem and after each residual stage. A residual decoder then upsamples the fused features with skip connections and produces a per-pixel class map.

Training uses pyramid supervision: besides the final logits, the decoder emits intermediate maps at coarser resolutions, and cross-entropy is summed over those outputs. Validation and test use the final map only. Metrics are pixel accuracy, mean class accuracy, and mean IoU.

## Model and data

- Backbones: ResNet-18, ResNet-34, or ResNet-50 (default ResNet-50), with optional ImageNet encoder weights
- Labels: SUN RGB-D 13-class or 37-class maps (default 37)
- Inputs are resized to 480×640; unlabeled pixels use ignore index 255
- Default data root: `dataset/SUN_RGBD-master`
- Dataset: [chrischoy/SUN_RGBD](https://github.com/chrischoy/SUN_RGBD)

## Training

```bash
python -m train
```

This trains RedNet on SUN RGB-D and writes checkpoints and metrics under `runs/rednet-<backbone>`. See `python -m train --help` for backbone, class count, and other options.

## Results

Three backbones were trained on 37-class SUN RGB-D. Validation uses 500 images held out of the training list; the test set is evaluated once with the selected checkpoint. Values are in percent. Bold marks the best of our models.

| Model | Val mIoU | Test pixel acc. | Test mean acc. | Test mIoU |
| --- | ---: | ---: | ---: | ---: |
| RedNet (ResNet-18) | 47.0 | 79.2 | 56.1 | 43.3 |
| RedNet (ResNet-34) | **50.7** | **80.2** | 57.2 | **45.5** |
| RedNet (ResNet-50) | 46.9 | 77.9 | **57.3** | 42.8 |
| RedNet (ResNet-34), published | — | 80.8 | 58.3 | 46.8 |
| RedNet (ResNet-50), published | — | 81.3 | 60.3 | 47.8 |

ResNet-34 is the strongest of our models, 1.3 points of test mIoU below the published ResNet-34 result.

![Validation mIoU and training loss](eval/figures/train.png)

Qualitative predictions on four evenly spaced test images (columns: RGB, depth, ground truth, ResNet-18, ResNet-34, ResNet-50):

![Qualitative SUN RGB-D test predictions](eval/figures/qualitative.jpg)

## Citation

```bibtex
@article{jiang2018rednet,
  title   = {RedNet: Residual Encoder-Decoder Network for Indoor RGB-D Semantic Segmentation},
  author  = {Jiang, Jindong and Zheng, Lunan and Luo, Fei and Zhang, Zhijun},
  journal = {arXiv preprint arXiv:1806.01054},
  year    = {2018}
}
```

SUN RGB-D data used in this project: [https://github.com/chrischoy/SUN_RGBD](https://github.com/chrischoy/SUN_RGBD)