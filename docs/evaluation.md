# Training and evaluation

## Standard prompt settings

The default configuration uses DGL auxiliary coefficients of 1.0 for text, audio, and visual prompts. Training, validation, and testing use the released manifest to select 25% noisy audio, with clean audio used for the remaining samples. This proportion is defined over each complete split. The visual-identifiable subset may have a different proportion because it inherits the same sample assignments.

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

Both evaluation tools use `fixed_mixed` by default with the supplied configuration. Add `--audio-source clean` for clean audio or `--audio-source mixed` for noisy audio on every sample. An explicit command-line source overrides the configuration, including any per-test source. Use the same source across methods and report it with the results.

## Training and checkpoint selection

The supplied configuration uses unit auxiliary coefficients and the fixed 25%-noisy-audio protocol. The release includes a correction to saved configuration metadata based on the authors' confirmation of the actual settings, as documented in [checkpoint.md](checkpoint.md). Multi-GPU training uses `torch.distributed.run`; the process count is set with `NPROC_PER_NODE`.

The native trainer retains multiple selection rules: `best.pth` tracks the main validation objective, while `best_avg_miou.pth` tracks average mIoU over the configured prompt settings. The published `best.pth` is the selected average-mIoU checkpoint renamed for distribution. To select the same type of model after a new training run, use that run's `best_avg_miou.pth`.

```bash
python eval.py --config configs/omnirseg.yaml \
  --checkpoint outputs/train/best_avg_miou.pth --tests all
```

Use `--resume /path/to/checkpoint.pth` to restore optimizer, scheduler, epoch, and RNG states. Use `--checkpoint` for model-weight initialization without restoring the complete training state.
