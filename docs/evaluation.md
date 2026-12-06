# Training and evaluation

## Standard prompt settings

`eval.py --tests all` evaluates text-only, visual-only, audio-only, and full-prompt inputs. Text, audio, and full-prompt tests use the complete test split; visual-only uses the 2,998 eligible test samples. Results from these different target populations should be reported separately.

```bash
python eval.py --config configs/omnirseg.yaml --checkpoint weights/best.pth --tests text
python eval.py --config configs/omnirseg.yaml --checkpoint weights/best.pth --tests visual
python eval.py --config configs/omnirseg.yaml --checkpoint weights/best.pth --tests audio
python eval.py --config configs/omnirseg.yaml --checkpoint weights/best.pth --tests omni
```

## Seven combinations on common targets

`tools/eval_combinations.py` evaluates T, V, A, T+V, T+A, A+V, and T+A+V on the same visual-identifiable subset. It omits unavailable prompt inputs while retaining the same trained network. No additional fine-tuning is performed.

```bash
python tools/eval_combinations.py --config configs/omnirseg.yaml \
  --checkpoint weights/best.pth --output outputs/combinations.json
```

For a short execution check, use `--max-samples 2 --workers 0`. The output explicitly records that the subset evaluation is incomplete.

To evaluate fixed 25% noisy audio with this tool, add `--audio-source fixed_mixed`. This selects clean/noisy WAVs using the released manifest. Use the chosen source consistently across methods and report it with the results.

## Training and checkpoint selection

The supplied configuration retains the released checkpoint's architecture, optimization parameters, and seed, with portable paths and logging disabled. Multi-GPU training uses `torch.distributed.run`; the process count is set with `NPROC_PER_NODE`.

The native trainer retains multiple selection rules: `best.pth` tracks the main validation objective, while `best_avg_miou.pth` tracks average mIoU over the configured prompt settings. The published `best.pth` is the selected average-mIoU checkpoint renamed for distribution. To select the same type of model after a new training run, use that run's `best_avg_miou.pth`.

Use `--resume /path/to/checkpoint.pth` to restore optimizer, scheduler, epoch, and RNG states. Use `--checkpoint` for model-weight initialization without restoring the complete training state.
