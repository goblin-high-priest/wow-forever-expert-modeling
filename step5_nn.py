'''
Step 5d: neural networks
  --model gru : the last 20 casts (spell embedding + time gap) -> GRU, concatenated with the
                current state features -> MLP -> 12 classes
  --model mlp : only the current state features (no sequence), used as an ablation
Training can be split into several runs: each run trains a few epochs and continues from the
last checkpoint. With --eval, the best model is evaluated on the test sets.
Run: python3 step5_nn.py --model gru --epochs 4   (repeat a few times)
     python3 step5_nn.py --model gru --eval
'''
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import K, HERE, RESULTS, load, feature_cols, tabular, metrics, bootstrap_ci, save_preds, record

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="gru", choices=["gru", "mlp"])
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--max_total", type=int, default=20)
parser.add_argument("--eval", action="store_true")
args = parser.parse_args()

torch.manual_seed(0)
torch.set_num_threads(4)
CACHE = os.path.join(HERE, "data", "processed", "nn_arrays.npz")
SEQ_LEN = 20


def build_arrays():
    '''
    Builds the network inputs once and caches them:
    X = standardized state features, seq = last SEQ_LEN spell labels (K = padding),
    gaps = log(1 + seconds since each of those casts)
    '''
    df = load()
    cols = feature_cols(df)
    keep = df[df.split.isin(["train", "val", "testA", "testB"])].reset_index(drop=True)

    X = tabular(keep, cols)
    mean = X[keep.split == "train"].mean(0)
    std = X[keep.split == "train"].std(0) + 1e-6
    X = ((X - mean) / std).astype(np.float32)

    seq = np.full((len(keep), SEQ_LEN), K, dtype=np.int64)  # K = padding
    gaps = np.zeros((len(keep), SEQ_LEN), dtype=np.float32)
    for i, (labels, dts) in enumerate(zip(keep.seq_labels, keep.seq_dt)):
        n = len(labels)
        if n:
            seq[i, SEQ_LEN - n:] = labels
            gaps[i, SEQ_LEN - n:] = np.log1p(dts)

    np.savez_compressed(
        CACHE, X=X, S=seq, D=gaps, y=keep.label.to_numpy(), split=keep.split.to_numpy(),
        group=keep.group.to_numpy(), player=keep.player.to_numpy()
    )


os.makedirs(os.path.dirname(CACHE), exist_ok=True)  # data/processed/ is not in the repository
if not os.path.exists(CACHE):
    start_time = time.time()
    build_arrays()
    print(f"Cached the network inputs ({time.time() - start_time:.0f}s)")

arrays = np.load(CACHE, allow_pickle=True)
X = arrays["X"]
seq = arrays["S"]
gaps = arrays["D"]
y = arrays["y"]
split = arrays["split"]


class Net(nn.Module):
    def __init__(self, num_features, use_seq):
        super().__init__()
        self.use_seq = use_seq
        if use_seq:
            self.emb = nn.Embedding(K + 1, 16)              # spell embedding (+1 for padding)
            self.gru = nn.GRU(17, 64, batch_first=True)     # 16-d embedding + 1 time gap
        self.head = nn.Sequential(
            nn.Linear(num_features + (64 if use_seq else 0), 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, K)
        )

    def forward(self, x, s, d):
        if self.use_seq:
            h = torch.cat([self.emb(s), d.unsqueeze(-1)], -1)
            _, h_last = self.gru(h)
            x = torch.cat([x, h_last[-1]], -1)
        return self.head(x)


name = f"nn_{args.model}"
ckpt_path = os.path.join(RESULTS, f"{name}_ckpt.pt")
best_path = os.path.join(RESULTS, f"{name}_best.pt")

# Instantiate the model, and resume from the checkpoint if there is one
net = Net(X.shape[1], args.model == "gru")
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
state = {"epoch": 0, "best": 1e9, "bad": 0}  # best = best val loss, bad = epochs without improvement
if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, weights_only=False)
    net.load_state_dict(ckpt["net"])
    optimizer.load_state_dict(ckpt["opt"])
    state = ckpt["state"]


def to_tensors(mask):
    ''' Returns (features, spell sequence, time gaps, labels) of the rows in mask as tensors '''
    return (torch.from_numpy(X[mask]), torch.from_numpy(seq[mask]),
            torch.from_numpy(gaps[mask]), torch.from_numpy(y[mask]))


train_data = to_tensors(split == "train")
val_data = to_tensors(split == "val")
loss_function = nn.CrossEntropyLoss()


def predict(data, batch_size=4096):
    ''' Returns the predicted probabilities (n, K) '''
    net.eval()
    outputs = []
    with torch.no_grad():
        for i in range(0, len(data[0]), batch_size):
            logits = net(data[0][i:i + batch_size], data[1][i:i + batch_size], data[2][i:i + batch_size])
            outputs.append(torch.softmax(logits, -1))
    return torch.cat(outputs).numpy()


if not args.eval:
    # Train for a few epochs, keep the model with the lowest validation loss
    start_time = time.time()
    for _ in range(args.epochs):
        if state["epoch"] >= args.max_total or state["bad"] >= 3:
            print("Converged or reached the max number of epochs")
            break

        net.train()
        perm = torch.randperm(len(train_data[0]))
        for i in range(0, len(perm), 512):
            batch = perm[i:i + 512]
            optimizer.zero_grad()
            outputs = net(train_data[0][batch], train_data[1][batch], train_data[2][batch])
            loss = loss_function(outputs, train_data[3][batch])
            loss.backward()
            optimizer.step()

        P_val = predict(val_data)
        y_val = val_data[3].numpy()
        val_loss = float(-np.log(np.clip(P_val[np.arange(len(P_val)), y_val], 1e-9, 1)).mean())
        val_acc = float((P_val.argmax(1) == y_val).mean())

        state["epoch"] += 1
        if val_loss < state["best"]:
            state["best"] = val_loss
            state["bad"] = 0
            torch.save(net.state_dict(), best_path)
        else:
            state["bad"] += 1
        torch.save({"net": net.state_dict(), "opt": optimizer.state_dict(), "state": state}, ckpt_path)

        print(
            f"epoch = {state['epoch']}, "
            f"validation loss = {val_loss:.4f}, "
            f"validation top1 = {val_acc:.3f} "
            f"({time.time() - start_time:.0f}s)",
            flush=True
        )
        if time.time() - start_time > 120:
            break

else:
    # Evaluate the best model
    net.load_state_dict(torch.load(best_path))
    group = arrays["group"]
    player = arrays["player"]

    results = {}
    for split_name in ("val", "testA", "testB"):
        mask = split == split_name
        P = predict(to_tensors(mask))
        save_preds(name, split_name, P)

        results[split_name] = metrics(y[mask], P)
        if split_name == "testA":
            results["testA_ci"] = bootstrap_ci(y[mask], P, player[mask])

        for g in ("top", "mid"):
            in_group = group[mask] == g
            results[f"{split_name}_{g}"] = metrics(y[mask][in_group], P[in_group])

    record(name, results)

    for split_name in ("testA", "testB"):
        print(
            f"{name}, {split_name}: "
            f"top1 = {results[split_name]['top1']:.3f}, "
            f"top3 = {results[split_name]['top3']:.3f}, "
            f"macro F1 = {results[split_name]['macro_f1']:.3f}, "
            f"top players top1 = {results[split_name + '_top']['top1']:.3f}, "
            f"mid players top1 = {results[split_name + '_mid']['top1']:.3f}"
        )
