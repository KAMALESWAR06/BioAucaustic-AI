# train_model.py — fixed version
import os, json, argparse
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from models import build_model

# ---------------------------------------------------------------------
# Load data safely and ensure correct shape
# ---------------------------------------------------------------------
def load_npz(path):
    d = np.load(path, allow_pickle=True)
    X = d["X"]
    y = d["y"]
    print(f"Loaded {path} -> X.shape={X.shape}, y.shape={y.shape}")

    # Ensure X has 4 dims: (N, 1, n_mels, T)
    if X.ndim == 3:
        X = X[:, None, :, :]       # add channel dim
    elif X.ndim == 2:
        raise ValueError(f"Unexpected 2D array in {path}, expected 3D or 4D (got {X.shape})")
    elif X.ndim != 4:
        raise ValueError(f"Invalid array shape {X.shape} in {path}")
    return torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

# ---------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_npz', default='data/processed/train.npz')
    ap.add_argument('--val_npz',   default='data/processed/val.npz')
    ap.add_argument('--class_map', default='data/processed/class_map.json')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--checkpoint', default='artifacts/checkpoints/model.pt')
    ap.add_argument('--export_onnx', default='artifacts/exports/model.onnx')
    args = ap.parse_args()

    # Load train/val sets
    Xtr, ytr = load_npz(args.train_npz)
    Xva, yva = load_npz(args.val_npz)

    # Infer mel bins (n_mels)
    n_mels = Xtr.shape[2]
    print(f"✅ Detected n_mels = {n_mels}")

    # Load class map
    with open(args.class_map) as f:
        class_to_idx = json.load(f)['class_to_idx']
    n_classes = len(class_to_idx)
    print(f"✅ Classes ({n_classes}): {list(class_to_idx.keys())}")

    # Prepare data loaders
    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(Xva, yva), batch_size=args.batch_size)

    # Model setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(n_mels=n_mels, n_classes=n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    best_val_loss = float('inf')
    for ep in range(args.epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                pred = logits.argmax(dim=1)
                correct += (pred == yb).sum().item()
        val_loss /= len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)

        print(f"Epoch {ep+1}/{args.epochs} - train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
            torch.save({'state_dict': model.state_dict(),
                        'n_mels': n_mels,
                        'n_classes': n_classes}, args.checkpoint)

            dummy = torch.randn(1, 1, n_mels, Xtr.shape[-1], device=device)
            os.makedirs(os.path.dirname(args.export_onnx), exist_ok=True)
            torch.onnx.export(model, dummy, args.export_onnx,
                              input_names=['mel'], output_names=['logits'], opset_version=11)
            print(f"💾 Saved checkpoint -> {args.checkpoint}")
            print(f"💾 Saved ONNX model -> {args.export_onnx}")

if __name__ == '__main__':
    main()
