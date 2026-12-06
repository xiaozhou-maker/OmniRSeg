# Step-by-step installation instructions

The code has been checked in a Python 3.11 environment with PyTorch 2.7.1, CUDA 12.6, torchvision 0.22.1, and Transformers 5.5.4. Run the following commands from the repository root.

**a. Create and activate a Conda environment.**

```bash
conda create -n omnirseg python=3.11 -y
conda activate omnirseg
```

**b. Install PyTorch and torchvision.**

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu126
```

**c. Install the remaining dependencies.**

```bash
python -m pip install -r requirements.txt
```

SwanLab is optional and disabled in the supplied configuration:

```bash
python -m pip install -r requirements-optional.txt
```

The network uses PyTorch operators and requires no additional CUDA-extension compilation or OpenMMLab installation.

## Initialization weights

Download the initialization files from their original model repositories:

| Encoder | Original release | Local directory |
|---|---|---|
| EUPE-ConvNeXt-B | [Meta](https://huggingface.co/facebook/EUPE-ConvNeXt-B) | `weights/EUPE-ConvNeXt-B/` |
| GTE-ModernBERT | [Alibaba-NLP](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) | `weights/gte-modernbert-base/` |
| HuBERT-Base | [Meta](https://huggingface.co/facebook/hubert-base-ls960) | `weights/hubert-base/` |

For example, with the Hugging Face CLI installed:

```bash
hf download facebook/EUPE-ConvNeXt-B --local-dir weights/EUPE-ConvNeXt-B
hf download Alibaba-NLP/gte-modernbert-base --local-dir weights/gte-modernbert-base
hf download facebook/hubert-base-ls960 --local-dir weights/hubert-base
```

The EUPE directory must contain `EUPE-ConvNeXt-B.pt`. Keep each Hugging Face encoder's configuration and tokenizer/feature-extractor files together with its pretrained parameters. The implementation initializes these encoders before restoring the complete OmniRSeg state, so these directories are required for both training and evaluation.

```text
weights/
  EUPE-ConvNeXt-B/EUPE-ConvNeXt-B.pt
  gte-modernbert-base/config.json
  gte-modernbert-base/model.safetensors
  gte-modernbert-base/tokenizer.json
  gte-modernbert-base/tokenizer_config.json
  gte-modernbert-base/special_tokens_map.json
  hubert-base/config.json
  hubert-base/preprocessor_config.json
  hubert-base/pytorch_model.bin
  best.pth
```

Set `OMNIRSEG_WEIGHTS_ROOT` to use an existing directory with this layout. Keep the original terms of the respective releases; EUPE weights use the [FAIR Noncommercial Research License](https://huggingface.co/facebook/EUPE-ConvNeXt-B).

The trained OmniRSeg checkpoint is listed in the [Model Zoo](../README.md#model-zoo). Data preparation and evaluation settings are described in [dataset.md](dataset.md) and [evaluation.md](evaluation.md).
