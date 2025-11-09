# Compute a simple diversity-based health score by inferring over all curated clips.
import os, glob, json, argparse, numpy as np, librosa, torch
from models import build_model

def make_mel(y, sr=16000, n_mels=96, n_fft=1024, hop_length=256):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = (S_db - S_db.mean()) / (S_db.std() + 1e-6)
    return S_db.astype(np.float32)

def shannon_entropy(p):
    p = p[p > 0]
    return -np.sum(p * np.log(p))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--curated_dir', default='data/curated')
    ap.add_argument('--class_map', default='data/processed/class_map.json')
    ap.add_argument('--checkpoint', default='artifacts/checkpoints/model.pt')
    args = ap.parse_args()

    with open(args.class_map) as f:
        class_to_idx = json.load(f)['class_to_idx']
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    n_classes = len(class_to_idx)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = None
    counts = np.zeros(n_classes, dtype=np.float64)

    for cls_dir in [d for d in os.listdir(args.curated_dir) if os.path.isdir(os.path.join(args.curated_dir, d))]:
        for wav in glob.glob(os.path.join(args.curated_dir, cls_dir, '*.wav')):
            y, sr = librosa.load(wav, sr=16000, mono=True)
            mel = make_mel(y, sr=sr)
            if model is None:
                model = build_model(n_mels=mel.shape[0], n_classes=n_classes).to(device)
                ckpt = torch.load(args.checkpoint, map_location=device)
                model.load_state_dict(ckpt['state_dict'])
                model.eval()
            x = torch.tensor(mel[None, None, ...], dtype=torch.float32).to(device)
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=1).cpu().numpy()[0]
            counts += probs

    if counts.sum() == 0:
        print("No audio found. Health score: 0")
        return
    p = counts / counts.sum()
    H = shannon_entropy(p)
    H_norm = float(H / (np.log(n_classes) + 1e-9))
    health_score = int(round(100 * H_norm))
    print("Species mixture:")
    for i, v in enumerate(p):
        print(f"  {idx_to_class[i]}: {v:.3f}")
    print(f"Shannon diversity: {H:.3f} (normalized {H_norm:.3f}) -> Health Score: {health_score}")

if __name__ == '__main__':
    main()
