import argparse, json, numpy as np, torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
from models import build_model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_npz', default='data/processed/dataset.npz')
    ap.add_argument('--class_map', default='data/processed/class_map.json')
    ap.add_argument('--checkpoint', default='artifacts/checkpoints/model.pt')
    args = ap.parse_args()

    data = np.load(args.data_npz, allow_pickle=True)
    X = torch.tensor(data['X'])
    y = torch.tensor(data['y'])
    n_mels = X.shape[2]
    with open(args.class_map) as f:
        class_to_idx = json.load(f)['class_to_idx']
    n_classes = len(class_to_idx)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(n_mels=n_mels, n_classes=n_classes).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    ds = TensorDataset(X, y)
    dl = DataLoader(ds, batch_size=32)
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss_sum += criterion(logits, yb).item() * xb.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += xb.size(0)
    print(f"Eval accuracy: {correct/total:.3f}, loss: {loss_sum/total:.4f}")

if __name__ == '__main__':
    main()
