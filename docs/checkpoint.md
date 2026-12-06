# Released checkpoint

- Repository: [JuneJayZ/OmniRSeg](https://www.modelscope.cn/models/JuneJayZ/OmniRSeg)
- File: `best.pth`
- Size: 3,810,661,373 bytes
- SHA-256: `76f005cf54ac65a8739b8bdecbc3e20e6217f92db03228998da7701a4ca61374`

The file is a training checkpoint containing model parameters, optimizer and scheduler states, RNG states, and configuration metadata.

## Configuration

`configs/omnirseg.yaml` and the checkpoint configuration use DGL auxiliary coefficients of 1.0 / 1.0 / 1.0 for text / audio / visual inputs and fixed 25% noisy audio for training, validation, and testing. The remaining samples use clean audio. The released manifest determines which samples use noisy audio.

## Configuration metadata correction

The authors confirmed that the previous checkpoint contained incorrect configuration metadata. This release corrects that metadata to the settings above. It does not retrain the model or alter its learned parameters. Model tensors, optimizer and scheduler states, RNG states, epoch, and stored validation metrics are preserved and checked for equality against the original file. Resaving changes the file checksum.

Other recorded settings include 40 planned epochs, seed 3407, four training processes, and batch size 1 per process. The saved `epoch` field is 33. New training runs write checkpoints to `outputs/train/`.

```bash
sha256sum weights/best.pth
```
