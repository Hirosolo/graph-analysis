# ============================================================
# 1️⃣ Setup & Imports
# ============================================================
import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential, BatchNorm1d, ReLU, ModuleList 
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.datasets import QM9 
from torch_geometric.loader import DataLoader
import os

# ============================================================
# 2️⃣ Dataset Loading & Normalization for QM9
# ============================================================
def get_qm9_data_loaders(path, batch_size):
    """
    Loads QM9, performs Z-score normalization on all 19 targets, and splits data (80/10/10).
    """
    # 1. Load the full QM9 dataset (This triggers download and preprocessing if files don't exist)
    print("⏳ Loading/Processing QM9 dataset. This may take several hours on first run...")
    dataset = QM9(root=path) 
    total_len = len(dataset)
    
    # 2. Normalization (Z-score for 19 targets)
    mean = dataset.y.mean(dim=0, keepdim=True)
    std = dataset.y.std(dim=0, keepdim=True)
    std[std == 0] = 1 
    dataset.y = (dataset.y - mean) / std

    print(f"✅ QM9 Loaded. Size: {total_len} graphs. {dataset.y.shape[1]} targets normalized.")

    # 3. Splitting (80/10/10)
    train_len = int(0.8 * total_len)
    val_len = int(0.1 * total_len)
    
    perm = torch.randperm(total_len)
    train_idx = perm[:train_len]
    val_idx = perm[train_len:train_len + val_len]
    test_idx = perm[train_len + val_len:] 

    train_dataset = dataset[train_idx]
    val_dataset = dataset[val_idx]
    test_dataset = dataset[test_idx]

    # 4. Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    num_features = train_dataset.num_features
    num_tasks = dataset.y.shape[1] 
    
    return train_loader, val_loader, test_loader, num_features, num_tasks

# ============================================================
# 3️⃣ GIN Model, Training & Evaluation Functions
# ============================================================
class GIN(torch.nn.Module):
    def __init__(self, in_dim, dim_h, out_dim, num_layers=6, dropout=0.5):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.layers = ModuleList()

        self.layers.append(GINConv(Sequential(Linear(in_dim, dim_h), BatchNorm1d(dim_h), ReLU(), Linear(dim_h, dim_h), ReLU())))
        for _ in range(num_layers - 1):
            self.layers.append(GINConv(Sequential(Linear(dim_h, dim_h), BatchNorm1d(dim_h), ReLU(), Linear(dim_h, dim_h), ReLU())))
        self.lin_out = Linear(dim_h, out_dim)

    def forward(self, x, edge_index, batch):
        for conv in self.layers:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_add_pool(x, batch)
        out = self.lin_out(x)
        return out 

def train(model, loader, optimizer, criterion, device):
    """Train for one epoch, returns MSELoss."""
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data.x, data.edge_index, data.batch), data.y) 
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate model using Mean Absolute Error (MAE) - Averaged over 19 targets"""
    model.eval()
    total_l1_sum = 0
    for data in loader:
        data = data.to(device)
        pred = model(data.x, data.edge_index, data.batch)
        total_l1_sum += F.l1_loss(pred, data.y, reduction='sum').item()
    return total_l1_sum / len(loader.dataset)

# ============================================================
# 4️⃣ Complete Training Pipeline (Modified)
# ============================================================
def train_gin_regression(
    model,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs=400,
    lr=0.0005,
    weight_decay=0.0,
):
    """
    Full training loop with LR scheduling, NO checkpointing, and full logging.
    """
    # Setup
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    criterion = torch.nn.MSELoss() 

    best_val_mae = float('inf')
    best_test_mae_at_best_val = float('inf')
    best_train_loss_at_best_val = float('inf')
    best_epoch = 0

    print("🚀 Starting training...\n")
    # Thêm Test MAE vào header
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Val MAE':<10} {'Test MAE':<10} {'LR':<10} {'Status'}")
    print("=" * 75)

    for epoch in range(1, epochs + 1):
        # Training (sử dụng MSELoss)
        train_loss = train(model, train_loader, optimizer, criterion, device)

        # Validation và Test (sử dụng MAE)
        val_mae = evaluate(model, val_loader, device)
        test_mae = evaluate(model, test_loader, device) # Chạy Test mỗi epoch để theo dõi

        # Learning rate scheduling
        scheduler.step(val_mae) 

        # Check for improvement (Dùng để theo dõi kết quả tốt nhất)
        status = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_test_mae_at_best_val = test_mae 
            best_train_loss_at_best_val = train_loss
            best_epoch = epoch
            status = "⭐ BEST"
        
        # In kết quả ra màn hình (Stdout)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"{epoch:<6} {train_loss:<12.4f} {val_mae:<10.4f} {test_mae:<10.4f} {current_lr:<10.6f} {status}")

    # Final summary (dựa trên epoch cuối cùng và kết quả tốt nhất)
    print("\n" + "=" * 75)
    print("📊 Final Run Summary:")
    print("=" * 75)
    print(f"wandb:          Epoch {epochs}")
    print(f"wandb:  Learning Rate {current_lr:.6f}") # LR sau epoch cuối
    print(f"wandb:      Test Loss {test_mae:.5f}") # Test MAE ở epoch cuối
    print(f"wandb:     Train Loss {train_loss:.5f}") # Train Loss ở epoch cuối
    print(f"wandb:       Val Loss {val_mae:.5f}") # Val MAE ở epoch cuối
    print(f"wandb:     best_epoch {best_epoch}")
    print(f"wandb: best_test_loss {best_test_mae_at_best_val:.4f}") # Test MAE tại epoch có Val MAE tốt nhất
    print(f"wandb:  best_val_loss {best_val_mae:.4f}") # Val MAE tốt nhất
    print("=" * 75)

    # KHÔNG TẢI BEST CHECKPOINT (vì không lưu) - Chỉ trả về model cuối cùng
    return model, best_test_mae_at_best_val

# ============================================================
# 5️⃣ Main Execution
# ============================================================
if __name__ == "__main__":
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Using device: {device}\n")

    # Parameters
    BATCH_SIZE = 128
    HIDDEN_DIM = 96
    NUM_LAYERS = 6
    EPOCHS = 400
    LR = 0.0005

    # 1. Tải và xử lý data QM9
    # SỬ DỤNG path cục bộ mặc định
    train_loader, val_loader, test_loader, num_features, num_tasks = \
        get_qm9_data_loaders(path='./datasets/qm9_data', batch_size=BATCH_SIZE)
    
    print(f"📊 Dataset Statistics:")
    print(f"   Train: {len(train_loader.dataset)} graphs")
    print(f"   Val:   {len(val_loader.dataset)} graphs")
    print(f"   Test:  {len(test_loader.dataset)} graphs")
    print(f"   Node features: {num_features}")
    print(f"   Number of Targets: {num_tasks}\n") 

    # 2. Initialize model
    model = GIN(
        in_dim=num_features,
        dim_h=HIDDEN_DIM, 
        out_dim=num_tasks, 
        num_layers=NUM_LAYERS,
        dropout=0.5
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"🔧 Model Architecture:")
    print(f"   Parameters: {total_params:,}")
    print(f"   Hidden dim: {HIDDEN_DIM}")
    print(f"   Layers: {NUM_LAYERS}\n")

    # 3. Train model
    trained_model, final_test_mae = train_gin_regression(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=EPOCHS,
        lr=LR,
        weight_decay=0.0,
    )

    print(f"\n✨ Training completed!")