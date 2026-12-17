<div align="center">

# Omni Referring Expression Segmentation for Earth Observation

[**Junjie Zhou**](https://multimodality.group/author/%E5%91%A8%E4%BF%8A%E6%9D%B0/)<sup>1,&#42;&nbsp;<img src="docs/assets/hhu_logo.png" alt="Hohai University" width="12" height="12" style="height:1em;vertical-align:middle;"></sup> (周俊杰), [**Liang Yao**](https://multimodality.group/author/%E5%A7%9A%E4%BA%AE/)<sup>1,&#42;&nbsp;<img src="docs/assets/hhu_logo.png" alt="Hohai University" width="12" height="12" style="height:1em;vertical-align:middle;"></sup> (姚亮), [**Chuanyi Zhang**](https://ai.hhu.edu.cn/2023/0809/c17670a264073/page.htm)<sup>1&nbsp;<img src="docs/assets/hhu_logo.png" alt="Hohai University" width="12" height="12" style="height:1em;vertical-align:middle;"></sup> (张传一), Haoyuan Wang<sup>1&nbsp;<img src="docs/assets/hhu_logo.png" alt="Hohai University" width="12" height="12" style="height:1em;vertical-align:middle;"></sup> (王皓远)

[**Qian Li**](https://cies.hhu.edu.cn/2024/1015/c21613a289936/page.htm)<sup>1&nbsp;<img src="docs/assets/hhu_logo.png" alt="Hohai University" width="12" height="12" style="height:1em;vertical-align:middle;"></sup> (李倩), [**Wenxiao Zhang**](https://jszy.hhu.edu.cn/zwx/)<sup>1&nbsp;<img src="docs/assets/hhu_logo.png" alt="Hohai University" width="12" height="12" style="height:1em;vertical-align:middle;"></sup> (张文逍), [**Fan Liu**](https://multimodality.group/author/%E5%88%98%E5%87%A1/)<sup>1,2,&dagger;&nbsp;<img src="docs/assets/hhu_logo.png" alt="Hohai University" width="12" height="12" style="height:1em;vertical-align:middle;"></sup> (刘凡)

<sup>&#42;</sup> Equal contribution. &nbsp; <sup>&dagger;</sup> Corresponding author.

<sup>1</sup> Hohai University<br>
<sup>2</sup> Key Laboratory of Water Big Data Technology of Ministry of Water Resources

**Model:** [OmniRSeg](https://www.modelscope.cn/models/JuneJayZ/OmniRSeg) &nbsp;&nbsp; **Dataset:** [OmniRSeg-70K](https://www.modelscope.cn/datasets/JuneJayZ/OmniRSeg-70K) &nbsp;&nbsp; **Paper:** [OmniRSeg]([https://openreview.net/pdf?id=XNmG4YvcTq](https://arxiv.org/abs/2612.19142))

</div>

## News

- **2026/12/06**: We have released the **training and evaluation code** on [GitHub](https://github.com/xiaozhou-maker/OmniRSeg).
- **2026/12/06**: We have released the **OmniRSeg-70K dataset** on [ModelScope](https://www.modelscope.cn/datasets/JuneJayZ/OmniRSeg-70K).
- **2026/12/06**: We have released the **OmniRSeg checkpoint** for `configs/omnirseg.yaml` on [ModelScope](https://www.modelscope.cn/models/JuneJayZ/OmniRSeg).

## Introduction

We present OmniRSeg, an omni referring expression segmentation model for remote sensing imagery. A shared condition-token interface allows text descriptions, spoken instructions, and masked visual references to guide target localization and mask prediction. OmniRSeg supports each prompt independently and all seven non-empty prompt combinations within one trained model.

### Method

[![OmniRSeg architecture](docs/assets/backbone.png)](docs/assets/backbone.pdf)

Available prompts are mapped to a common condition-token interface and condition target-image feature extraction and shared mask decoding. Full-prompt and individual-prompt supervision are combined with disentangled gradient learning to support joint prompt use while retaining each modality's standalone capability.

### Dataset

[![Overview of OmniRSeg-70K](docs/assets/dataset.png)](docs/assets/dataset.pdf)

OmniRSeg-70K extends existing image–text–mask annotations with synthesized speech and category-matched visual references. It contains 69,853 referring samples across 26 categories. The target masks are shared across prompt forms. Visual-only evaluation uses a visual-identifiable subset, and the seven-combination evaluation compares identical targets within this subset.

The dataset is publicly available on [ModelScope](https://www.modelscope.cn/datasets/JuneJayZ/OmniRSeg-70K).

## Getting Started

### Installation

```bash
git clone https://github.com/xiaozhou-maker/OmniRSeg.git
cd OmniRSeg
```

Refer to [install.md](docs/install.md) to prepare the environment and pretrained encoders.

### Data Preparation

Download OmniRSeg-70K from [ModelScope](https://www.modelscope.cn/datasets/JuneJayZ/OmniRSeg-70K). See [dataset.md](docs/dataset.md) for extraction instructions and the directory layout.

```bash
export OMNIRSEG_DATA_ROOT=/path/to/OmniRSeg-70K
export OMNIRSEG_WEIGHTS_ROOT=/path/to/weights
```

### Training

Prepare the pretrained encoders described in [install.md](docs/install.md), then train with the default configuration. It uses auxiliary coefficients of 1 for text, audio, and visual prompts and the released manifest to select 25% noisy audio in the training, validation, and test splits:

```bash
NPROC_PER_NODE=4 bash scripts/train.sh
```

For a single GPU:

```bash
python train.py --config configs/omnirseg.yaml --modality omni --disable-swanlab
```

After training, evaluate the checkpoint selected by average validation mIoU:

```bash
python eval.py --config configs/omnirseg.yaml \
  --checkpoint outputs/train/best_avg_miou.pth --tests all
```

The single-GPU command changes the effective batch size relative to the four-GPU setup. The training settings recorded with the existing downloadable checkpoint are documented separately in [checkpoint.md](docs/checkpoint.md).

The configuration, checkpoint selection, and evaluation settings are described in [evaluation.md](docs/evaluation.md).

### Segmentation Evaluation

Evaluate text-only, visual-only, audio-only, and full-prompt segmentation:

```bash
python eval.py --config configs/omnirseg.yaml \
  --checkpoint weights/best.pth --tests all
```

The default evaluation uses the fixed 25% noisy-audio manifest. Add `--audio-source clean` for clean-audio evaluation.

Evaluate all seven prompt combinations on the same eligible target samples:

```bash
python tools/eval_combinations.py --config configs/omnirseg.yaml \
  --checkpoint weights/best.pth --output outputs/combinations.json
```

### Visualization

Export a prediction, an overlay, and the target mask for an eligible test sample:

```bash
python tools/visualize.py --config configs/omnirseg.yaml \
  --checkpoint weights/best.pth --prompts T+A+V --index 0 \
  --output outputs/visualization
```

Use `--prompts T`, `A`, `V`, `T+A`, `T+V`, `A+V`, or `T+A+V` to select the available input types.

See [visualization.md](docs/visualization.md) for the output files and additional options.

## Model Zoo

Trained weights are hosted on [ModelScope](https://www.modelscope.cn/models/JuneJayZ/OmniRSeg).

| Model | Dataset | Encoders | Image size | Weights | Config |
|---|---|---|---|---|---|
| OmniRSeg | OmniRSeg-70K | GTE-ModernBERT / EUPE-ConvNeXt-B / HuBERT-Base | 896 × 896 | [best.pth](https://www.modelscope.cn/api/v1/models/JuneJayZ/OmniRSeg/repo?Revision=master&FilePath=best.pth) | [config](configs/omnirseg.yaml) |

```bash
mkdir -p weights
wget -O weights/best.pth \
  'https://www.modelscope.cn/api/v1/models/JuneJayZ/OmniRSeg/repo?Revision=master&FilePath=best.pth'
```

The download is a native training checkpoint containing model, optimizer, scheduler, and training metadata. See [checkpoint.md](docs/checkpoint.md) for its SHA-256 and retained configuration.

## Acknowledgement

We thank the following open-source projects and research contributions:

- [RemoteSAM](https://github.com/1e12Leon/RemoteSAM)
- [RMSIN](https://github.com/Lsan2401/RMSIN)
- [EUPE](https://github.com/facebookresearch/EUPE)
- [GTE-ModernBERT](https://huggingface.co/Alibaba-NLP/gte-modernbert-base)
- [HuBERT](https://huggingface.co/facebook/hubert-base-ls960)
- [Disentangled Gradient Learning](https://openaccess.thecvf.com/content/ICCV2025/papers/Wei_Boosting_Multimodal_Learning_via_Disentangled_Gradient_Learning_ICCV_2025_paper.pdf)

OmniRSeg-70K builds on RRSISD and RISBench, whose authors we also thank.

## Contact

Please open an [issue](https://github.com/xiaozhou-maker/OmniRSeg/issues) for questions about OmniRSeg.
