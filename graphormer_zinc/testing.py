import os
# reduce fragmentation (helpful on Colab)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,expandable_segments:True")


import torch
import gc
from torch_geometric.datasets import ZINC
from torch_geometric.loader import DataLoader
from torch.utils.data import Subset
from torch_geometric.nn.pool import global_mean_pool
from torch import nn
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import time, random, numpy as np

from graphormer.model import Graphormer
from graphormer.functional import precalculate_custom_attributes, precalculate_paths

# -----------------------
# Hyperparameters (Table 4)
# -----------------------
CONFIG = {
    "dataset": "ZINC",
    "num_layers": 6,
    "node_dim": 96,          # embedding size
    "ff_dim": 192,
    "n_heads": 4,
    "max_in_degree": 5,
    "max_out_degree": 5,
    "max_path_distance": 5,
    "effective_batch_size": 128,  # as in table
    "physical_batch_size": 16,    # how many graphs per DataLoader batch (adjust for OOM)
    "lr": 5e-4,
    "epochs": 400,
    "weight_decay": 0.0,
    "dropout": 0.0,
    "patience": 20,
    "seed": 1,
    # --- MODIFIED LINE ---
    "checkpoint_dir": "./graphormer_checkpoints", # Checkpoint folder in the same directory as the script
    # ---------------------
    "save_every_epochs": 10
}

# compute accumulation steps
accum_steps = max(1, CONFIG["effective_batch_size"] // CONFIG["physical_batch_size"])

# -----------------------
# Device & seeds
# -----------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])
random.seed(CONFIG["seed"])
if DEVICE == "cuda":
    torch.cuda.manual_seed_all(CONFIG["seed"])

# -----------------------
# Ensure checkpoint dir
# -----------------------
CKPT_DIR = CONFIG["checkpoint_dir"]
os.makedirs(CKPT_DIR, exist_ok=True)

# -----------------------
# Load dataset (subset ZINC)
# -----------------------
print("Loading dataset...")
dataset = ZINC(root="./", subset=True)
print(f"Loaded dataset: {dataset}, samples = {len(dataset)}")

# Precompute light degree attributes (cheap)
print("Precomputing degree attributes (light)...")
modified_data_list = []
for data in tqdm(dataset, desc="degree attrs"):
    modified = precalculate_custom_attributes(
        data,
        max_in_degree=CONFIG["max_in_degree"],
        max_out_degree=CONFIG["max_out_degree"]
    )
    modified_data_list.append(modified)

from torch_geometric.data import Dataset
class ModifiedDataset(Dataset):
    def __init__(self, data_list):
        super().__init__()
        self.data_list = data_list
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        return self.data_list[idx]

modified_dataset = ModifiedDataset(modified_data_list)
train_ids, test_ids = train_test_split(list(range(len(modified_dataset))), test_size=0.2, random_state=CONFIG["seed"])
train_loader = DataLoader(Subset(modified_dataset, train_ids), batch_size=CONFIG["physical_batch_size"], shuffle=True)
test_loader  = DataLoader(Subset(modified_dataset, test_ids),  batch_size=CONFIG["physical_batch_size"], shuffle=False)

print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")
print(f"Effective batch size = {CONFIG['effective_batch_size']} (accumulation steps = {accum_steps}, physical batch = {CONFIG['physical_batch_size']})")

# -----------------------
# Build model
# -----------------------
model = Graphormer(
    num_layers=CONFIG["num_layers"],
    input_node_dim=dataset.num_node_features,
    node_dim=CONFIG["node_dim"],
    input_edge_dim=dataset.num_edge_features,
    edge_dim=CONFIG["node_dim"],
    output_dim=1,
    n_heads=CONFIG["n_heads"],
    ff_dim=CONFIG["ff_dim"],
    max_in_degree=CONFIG["max_in_degree"],
    max_out_degree=CONFIG["max_out_degree"],
    max_path_distance=CONFIG["max_path_distance"]
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=CONFIG["patience"], factor=0.5)
criterion = nn.L1Loss(reduction="mean")  # MAE

# -----------------------
# Checkpoint helpers
# -----------------------
def save_checkpoint(epoch, model, optimizer, scheduler, loss):
    ckpt_path = os.path.join(CKPT_DIR, f"graphormer_epoch{epoch}.pt")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
        'config': CONFIG
    }, ckpt_path)
    # flush to disk
    try:
        os.sync()
    except:
        pass
    print(f"Saved checkpoint: {ckpt_path}")

def load_latest_checkpoint():
    ckpts = [f for f in os.listdir(CKPT_DIR) if f.endswith(".pt")]
    if not ckpts:
        return None
    # Lấy số epoch từ tên file (vd: graphormer_epoch23.pt -> 23)
    ckpts = sorted(ckpts, key=lambda x: int(x.split("epoch")[1].split(".")[0]))
    latest_ckpt = ckpts[-1]
    path = os.path.join(CKPT_DIR, latest_ckpt)
    print("Loading checkpoint:", path)
    return torch.load(path, map_location=DEVICE)

checkpoint = load_latest_checkpoint()
start_epoch = 1
best_loss = float('inf')
if checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_loss = checkpoint.get('loss', best_loss)
    print("Resumed from epoch", checkpoint['epoch'])

# -----------------------
# Training loop (on-the-fly per-batch path calc, gradient accumulation)
# -----------------------
total_train_batches = len(train_loader)
total_test_batches = len(test_loader)

for epoch in range(start_epoch, CONFIG["epochs"] + 1):
    model.train()
    epoch_start = time.time()
    running_loss = 0.0
    optimizer.zero_grad()
    accum_counter = 0

    pbar = tqdm(enumerate(train_loader), total=total_train_batches, desc=f"Epoch {epoch} [Train]")
    for i, batch in pbar:
        # compute path encodings for this batch (CPU-bound) then move to DEVICE
        try:
            _, _, node_paths_length, edge_paths_tensor, edge_paths_length = precalculate_paths(
                batch, max_path_distance=CONFIG["max_path_distance"]
            )
        except Exception as e:
            print("Error in precalculate_paths:", e)
            raise

        # move path tensors to device
        batch.node_paths_length = node_paths_length.to(DEVICE)
        batch.edge_paths_tensor = edge_paths_tensor.to(DEVICE)
        batch.edge_paths_length = edge_paths_length.to(DEVICE)

        # ensure edge_attr shape is [E, edge_features]
        if hasattr(batch, "edge_attr"):
            ea = batch.edge_attr
            if ea is not None:
                if ea.dim() == 2 and ea.shape[0] == 1:
                    batch.edge_attr = ea.T.contiguous()
                elif ea.dim() == 1:
                    batch.edge_attr = ea.unsqueeze(-1)

        batch = batch.to(DEVICE)
        y = batch.y.view(-1, 1).float().to(DEVICE)

        # forward
        out_nodes = model(batch)                   # expected shape [num_nodes, embed_dim] or [num_nodes, ...]
        graph_out = global_mean_pool(out_nodes, batch.batch)  # [batch_size_physical, 1]
        loss = criterion(graph_out, y) / accum_steps   # scale for accumulation
        loss.backward()

        running_loss += loss.item() * accum_steps * batch.num_graphs  # un-scale for logging
        accum_counter += 1

        # optimizer step only every accum_steps
        if accum_counter % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            accum_counter = 0

        # clean up and avoid fragmentation
        del node_paths_length, edge_paths_tensor, edge_paths_length, batch, out_nodes, graph_out, y
        torch.cuda.empty_cache()
        gc.collect()

        pbar.set_postfix({'loss': f"{(running_loss/( (i+1)*CONFIG['physical_batch_size'] )):.4f}"})

    avg_train_loss = running_loss / len(train_ids)

    # -----------------------
    # Validation
    # -----------------------
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc=f"Epoch {epoch} [Eval]")):
            _, _, node_paths_length, edge_paths_tensor, edge_paths_length = precalculate_paths(
                batch, max_path_distance=CONFIG["max_path_distance"]
            )
            batch.node_paths_length = node_paths_length.to(DEVICE)
            batch.edge_paths_tensor = edge_paths_tensor.to(DEVICE)
            batch.edge_paths_length = edge_paths_length.to(DEVICE)

            if hasattr(batch, "edge_attr"):
                ea = batch.edge_attr
                if ea is not None:
                    if ea.dim() == 2 and ea.shape[0] == 1:
                        batch.edge_attr = ea.T.contiguous()
                    elif ea.dim() == 1:
                        batch.edge_attr = ea.unsqueeze(-1)

            batch = batch.to(DEVICE)
            y = batch.y.view(-1, 1).float().to(DEVICE)

            out_nodes = model(batch)
            graph_out = global_mean_pool(out_nodes, batch.batch)
            loss = criterion(graph_out, y)
            val_loss += loss.item() * batch.num_graphs

            del node_paths_length, edge_paths_tensor, edge_paths_length, batch, out_nodes, graph_out, y
            torch.cuda.empty_cache()
            gc.collect()

    avg_val_loss = val_loss / len(test_ids)
    scheduler.step(avg_val_loss)

    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch:03d} Train_MAE={avg_train_loss:.6f} Val_MAE={avg_val_loss:.6f} Time={epoch_time:.1f}s")

    # save checkpoint
    if epoch % CONFIG["save_every_epochs"] == 0 or avg_val_loss < best_loss:
        save_checkpoint(epoch, model, optimizer, scheduler, avg_val_loss)
        best_loss = min(best_loss, avg_val_loss)

print("Training complete.")
