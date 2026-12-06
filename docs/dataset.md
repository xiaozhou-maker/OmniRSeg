# OmniRSeg-70K

Download the files from [ModelScope](https://www.modelscope.cn/datasets/JuneJayZ/OmniRSeg-70K):

- `images.zip`
- `Design_Audio.zip`
- `Mixed_Audio.zip`
- `omnirseg/refs(unc)_omni.p`
- `omnirseg/instances.json`
- `audio_noise_manifest_25pct.json`

Extract all three ZIPs into the same dataset root. Each archive already contains its top-level directory:

```bash
mkdir -p /path/to/OmniRSeg-70K
unzip images.zip -d /path/to/OmniRSeg-70K
unzip Design_Audio.zip -d /path/to/OmniRSeg-70K
unzip Mixed_Audio.zip -d /path/to/OmniRSeg-70K
```

Place the annotation files and noise manifest under the same root:

```text
OmniRSeg-70K/
  images/omnirseg/JPEGImages/
  Design_Audio/
  Mixed_Audio/
  omnirseg/
    refs(unc)_omni.p
    instances.json
  audio_noise_manifest_25pct.json
```

```bash
export OMNIRSEG_DATA_ROOT=/path/to/OmniRSeg-70K
```

The dataset contains 38,471 training, 11,753 validation, and 19,629 test samples. The visual-identifiable subsets contain 6,332, 1,556, and 2,998 samples, respectively. Category-matched reference images are already included in the image pool; no separate duplicate reference-image download is required.

The referring records provide text, target/category IDs, visual reference IDs, and visual-only eligibility. Pixel-level masks are stored in `instances.json`. Clean and noisy WAV files are indexed by referring ID. The noise manifest selects the samples that use `Mixed_Audio` under the fixed 25% setting; all other IDs use `Design_Audio`.

Both audio directories contain 69,853 files. A noisy file's existence does not select it automatically: the configured audio source and noise manifest control its use.

The supplied configuration uses `fixed_mixed` for training, validation, and testing, with the released 25% manifest. This selects noisy samples deterministically rather than drawing a new 25% subset on each iteration.
