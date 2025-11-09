# Handles variable-length audio by padding/truncating mel-spectrograms.
# Output: data/processed/train.npz, val.npz, class_map.json

import os, json, argparse, glob
import numpy as np
import librosa

def make_mel(path, sr=16000, n_mels=96, n_fft=1024, hop_length=256, target_frames=128):
    y, _ = librosa.load(path, sr=sr, mono=True)
    if len(y) == 0:
        raise RuntimeError(f"Empty audio: {path}")
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = (S_db - S_db.mean()) / (S_db.std() + 1e-6)

    # pad or truncate to fixed time dimension
    if S_db.shape[1] < target_frames:
        pad = target_frames - S_db.shape[1]
        S_db = np.pad(S_db, ((0,0),(0,pad)), mode='constant')
    else:
        S_db = S_db[:, :target_frames]

    return S_db.astype(np.float32)

def scan_classes(split_dir):
    return sorted([d for d in os.listdir(split_dir)
                   if os.path.isdir(os.path.join(split_dir, d))])

def build_split(split_root, class_to_idx, out_npz, sr=16000, n_mels=96, target_frames=128):
    X, y, paths = [], [], []
    for cls, idx in class_to_idx.items():
        wavs = []
        for ext in ("*.wav","*.WAV","*.flac","*.mp3","*.ogg","*.m4a"):
            wavs += glob.glob(os.path.join(split_root, cls, ext))
        for w in sorted(wavs):
            try:
                mel = make_mel(w, sr=sr, n_mels=n_mels, target_frames=target_frames)
                X.append(mel[None, ...])  # (1, n_mels, T)
                y.append(idx)
                paths.append(os.path.relpath(w))
            except Exception as e:
                print(f"⚠️ Skipping {w}: {e}")
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez_compressed(out_npz, X=X, y=y, paths=np.array(paths))
    return len(X)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True, help="Folder containing train/ and val/")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--n_mels", type=int, default=96)
    ap.add_argument("--target_frames", type=int, default=128,
                    help="Number of frames to pad/truncate each mel to")
    args = ap.parse_args()

    train_dir = os.path.join(args.dataset_root, "train")
    val_dir   = os.path.join(args.dataset_root, "val")
    if not (os.path.isdir(train_dir) and os.path.isdir(val_dir)):
        raise SystemExit("Dataset must contain train/ and val/ subfolders.")

    classes = scan_classes(train_dir)
    class_to_idx = {c:i for i,c in enumerate(classes)}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "class_map.json"), "w") as f:
        json.dump({"class_to_idx": class_to_idx}, f, indent=2)

    print("Classes:", classes)
    n_train = build_split(train_dir, class_to_idx,
                          os.path.join(args.out_dir, "train.npz"),
                          sr=args.sr, n_mels=args.n_mels,
                          target_frames=args.target_frames)
    n_val = build_split(val_dir, class_to_idx,
                        os.path.join(args.out_dir, "val.npz"),
                        sr=args.sr, n_mels=args.n_mels,
                        target_frames=args.target_frames)

    print(f"✅ Saved train={n_train}, val={n_val} into {args.out_dir}")

if __name__ == "__main__":
    main()