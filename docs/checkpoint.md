# Released checkpoint

- Repository: [JuneJayZ/OmniRSeg](https://www.modelscope.cn/models/JuneJayZ/OmniRSeg)
- File: `best.pth`
- Size: 3,810,950,669 bytes
- SHA-256: `350afdd17b084e36df51d6a2f0a0b7efb7087d67125ec15100272b92b71cf04e`

The file is the native training checkpoint. Its model tensors, optimizer and scheduler states, and recorded training metadata were retained when it was renamed for publication.

The saved configuration records 40 planned epochs, seed 3407, four training processes, batch size 1 per process, clean audio for training/evaluation, and DGL auxiliary coefficients of 1.0 / 1.25 / 1.0 for text / audio / visual inputs. The supplied configuration retains these values and replaces machine-specific paths and logging settings. The raw saved epoch field is 33.

These are the settings retained with this particular released weight file. Audio-noise experiments are separate configurations and should identify their own training and evaluation sources.

```bash
sha256sum weights/best.pth
```
