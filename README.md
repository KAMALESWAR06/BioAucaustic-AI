# Real-Time Bioacoustic AI (ML-First, Laptop Only)

Minimal, working pipeline to train and run a wildlife species detector on environmental audio.  
No mobile app or backend required. Everything runs locally.

## Folder layout
- `data/curated/<class>/*.wav` — place short clips per class here (e.g., `guillemot`, `kittiwake`, `noise`).
- `data/processed/` — generated features and class map.
- `artifacts/` — trained models and exports.

## Quickstart
1) Install deps:
   ```bash
   pip install torch torchvision torchaudio librosa numpy soundfile
