import argparse, json, torch, numpy as np, librosa
from models import build_model

def make_mel(path, sr=16000, n_mels=96, n_fft=1024, hop_length=256):
    y, _ = librosa.load(path, sr=sr, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = (S_db - S_db.mean()) / (S_db.std() + 1e-6)
    return S_db.astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audio', required=True, help='Path to a wav file')
    ap.add_argument('--class_map', default='data/processed/class_map.json')
    ap.add_argument('--checkpoint', default='artifacts/checkpoints/model.pt')
    args = ap.parse_args()

    with open(args.class_map) as f:
        class_to_idx = json.load(f)['class_to_idx']
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    mel = make_mel(args.audio)
    n_mels = mel.shape[0]
    x = torch.tensor(mel[None, None, ...])  # (1,1,n_mels,T)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(n_mels=n_mels, n_classes=len(class_to_idx)).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    top_idx = int(probs.argmax())
    print('Top class:', idx_to_class[top_idx], 'prob=', float(probs[top_idx]))
    order = np.argsort(-probs)[:3]
    for i in order:
        print(f"  {idx_to_class[int(i)]}: {float(probs[i]):.3f}")

if __name__ == '__main__':
    main()
