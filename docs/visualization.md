# OmniRSeg-70K visualization

Prepare the dataset, pretrained encoders, and trained checkpoint as described in [dataset.md](dataset.md) and [install.md](install.md). Select an eligible test sample and the available prompts:

```bash
python tools/visualize.py --config configs/omnirseg.yaml \
  --checkpoint weights/best.pth --prompts T+A+V --index 0 \
  --output outputs/visualization
```

The tool uses the visual-identifiable test subset so that the same sample can be examined with any of the seven prompt combinations. `--index` is a position in that subset. Run `python tools/visualize.py --help` for all options.

| File | Content |
|---|---|
| `image.png` | Target image resized to the model input grid |
| `prediction.png` | Predicted binary mask |
| `overlay.png` | Prediction overlaid on the target image |
| `target.png` | Ground-truth target mask for inspection |
| `prompt.json` | Selected prompt combination and sample metadata |

The images are exported at the configured model resolution. Ground-truth masks are used for inspection and are not supplied to target-image mask prediction. Visual inputs use the annotated reference object's mask.

For text-only, audio-only, or visual-only examples, set `--prompts T`, `--prompts A`, or `--prompts V`. The other supported combinations are `T+A`, `T+V`, `A+V`, and `T+A+V`.
