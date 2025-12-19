import argparse
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
import torch_geometric as pyg

from src.utils import *
from src.model import *

# --------------------------------- ARGPARSE -------------------------------- #

parser = argparse.ArgumentParser()

parser.add_argument("--outdir", type=str, default="checkpoints")
parser.add_argument("--model", type=str, required=True)

parser.add_argument("--dir", type=str, default="qm9")

parser.add_argument("--device", type=int, default=0)
parser.add_argument("--seed", type=int, default=1)

parser.add_argument("--max_dis", type=int, default=5)
parser.add_argument("--num_layer", type=int, default=6)
parser.add_argument("--dim_embed", type=int, default=96)

parser.add_argument("--bs", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--wd", type=float, default=0)
parser.add_argument("--epochs", type=int, default=400)

parser.add_argument("--resume", type=str, default=None)

args = parser.parse_args()

# --------------------------------- SEED ------------------------------------ #

torch.manual_seed(args.seed)
np.random.seed(args.seed)
random.seed(args.seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)
    import torch.backends.cudnn as cudnn
    cudnn.deterministic = True
    cudnn.benchmark = False

device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

# ------------------------------- MODEL CONFIG ------------------------------- #

if args.model == "SWL_VS":    layer = ["uv", "uu", "vv"], "uG"
if args.model == "SWL_SV":    layer = ["uv", "uu", "vv"], "vG"
if args.model == "PSWL_VS":   layer = ["uv", "uu", "vv"], "uG"
if args.model == "PSWL_SV":   layer = ["uv", "uu", "vv"], "vG"
if args.model == "GSWL":      layer = ["uv", "uu", "vv"], "uG"
if args.model == "SSWL":      layer = ["uv", "uu", "vv"], "uG"
if args.model == "SSWL_P":    layer = ["uv", "uu", "vv"], "uG"
if args.model == "SSWL_G":    layer = ["uv", "uu", "vv"], "uG"
if args.model == "SSWL_PG":   layer = ["uv", "uu", "vv"], "uG"

layer=["uv","uu","vv"]
# ------------------------------- LOAD DATASET ------------------------------- #

full_dataset = pyg.datasets.QM9(root=args.dir, transform=subgraph(layer + [Pool]))

dataset_len = len(full_dataset)
train_len = int(dataset_len * 0.8)
val_len = int(dataset_len * 0.1)
test_len = dataset_len - train_len - val_len

train_dataset = full_dataset[:train_len]
val_dataset = full_dataset[train_len:train_len + val_len]
test_dataset = full_dataset[train_len + val_len:]

# ------------------------------ NORMALIZATION ------------------------------- #

y_train = torch.stack([d.y for d in train_dataset])
mean = y_train.mean(dim=0, keepdim=True)
std = y_train.std(dim=0, keepdim=True)
std[std == 0] = 1

def normalize_dataset(ds, mean, std):
    for d in ds:
        d.y = (d.y - mean) / std
    return ds

train_dataset = normalize_dataset(train_dataset, mean, std)
val_dataset   = normalize_dataset(val_dataset, mean, std)
test_dataset  = normalize_dataset(test_dataset, mean, std)

# -------------------------------- DATALOADERS ------------------------------- #

dataloader = {
    "train": DataLoader(train_dataset, batch_size=args.bs, num_workers=4, shuffle=True),
    "val":   DataLoader(val_dataset,   batch_size=args.bs, num_workers=4, shuffle=False),
    "test":  DataLoader(test_dataset,  batch_size=args.bs, num_workers=4, shuffle=False),
}

# -------------------------------- BUILD MODEL ------------------------------ #

As = [(Agg(["vv","uu"]), args.dim_embed) for _ in range(args.num_layer)]

model = GNN(
    input_dim=train_dataset.num_node_features,
    hidden_dim=args.dim_embed,
    odim=train_dataset[0].y.numel(),
    max_dis=args.max_dis,
    encode=True,
    As=As
).to(device)

# -------------------------------- LOSS FN ---------------------------------- #

critn = nn.L1Loss()

# -------------------------------- TRAIN / EVAL ------------------------------ #

def train(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0

    for batch in loader:
        batch = batch.to(device)

        pred = model(batch)
        y = batch.y

        if pred.shape != y.shape:
            pred = pred.view(y.size())

        loss = criterion(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0

    for batch in loader:
        batch = batch.to(device)

        pred = model(batch)
        y = batch.y

        if pred.shape != y.shape:
            pred = pred.view(y.size())

        loss = criterion(pred, y)
        total_loss += loss.item() * batch.num_graphs

    return total_loss / len(loader.dataset)

# ------------------------------- MAIN LOOP --------------------------------- #

optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optim, mode='min', factor=0.5, patience=20
)

start_epoch = 0
best_loss = float('inf')

tag = f"qm9.{args.model}.{args.bs}.{args.max_dis}.{args.wd}.{args.seed}"
os.makedirs(args.outdir, exist_ok=True)
log_file = open(os.path.join(args.outdir, f"{tag}.txt"), "w")

ckpt_dir = os.path.join(args.outdir, "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)

from tqdm import tqdm
pbar = tqdm(range(start_epoch, args.epochs))

for epoch in pbar:
    loss_train = train(model, dataloader["train"], critn, optim)
    loss_val   = evaluate(model, dataloader["val"], critn)
    loss_test  = evaluate(model, dataloader["test"], critn)

    is_best = loss_val < best_loss
    if is_best:
        best_loss = loss_val

    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optim.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "val_metric": loss_val,
        "test_metric": loss_test,
        "best_loss": best_loss,
        "mean": mean,
        "std": std,
    }

    if (epoch + 1) % 50 == 0:
        torch.save(ckpt, os.path.join(ckpt_dir, f"epoch_{epoch+1}_{tag}.pt"))

    if is_best:
        torch.save(ckpt, os.path.join(ckpt_dir, f"best_{tag}.pt"))

    print(
        optim.param_groups[0]['lr'],
        loss_train,
        loss_val,
        loss_test,
        sep="\t",
        file=log_file,
        flush=True
    )

    pbar.set_postfix({
        "lr": optim.param_groups[0]['lr'],
        "loss": loss_train,
        "val_norm": loss_val,
        "test_norm": loss_test,
    })

    sched.step(loss_val)

log_file.close()

