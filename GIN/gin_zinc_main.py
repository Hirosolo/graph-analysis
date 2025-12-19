import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential, BatchNorm1d, ReLU, ModuleList  
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.datasets import ZINC
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os

# ============================================================
# 2️⃣ Dataset
# ============================================================
path = 'datasets/zinc12k'
train_dataset = ZINC(root=path, subset=True, split='train')
val_dataset = ZINC(root=path, subset=True, split='val')
test_dataset = ZINC(root=path, subset=True, split='test')

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

print(f"📊 Dataset Statistics:")
print(f"   Train: {len(train_dataset)} graphs")
print(f"   Val:   {len(val_dataset)} graphs")
print(f"   Test:  {len(test_dataset)} graphs")
print(f"   Node features: {train_dataset.num_features}")
print(f"   Task: Regression (continuous value)\n")

# ============================================================
# 2️⃣ GIN Model for Regression
# ============================================================
class GIN(torch.nn.Module):
    """
    Graph Isomorphism Network (GIN) for Graph Regression

    Args:
        in_dim: Number of input node features
        dim_h: Hidden dimension size
        num_layers: Number of GIN layers
        dropout: Dropout rate (default: 0.5)
    """
    def __init__(self, in_dim, dim_h, num_layers=6, dropout=0.5):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.layers = ModuleList()

        # First layer
        self.layers.append(GINConv(
            Sequential(
                Linear(in_dim, dim_h),
                BatchNorm1d(dim_h),
                ReLU(),
                Linear(dim_h, dim_h),
                ReLU()
            )
        ))

        # Hidden layers
        for _ in range(num_layers - 1):
            self.layers.append(GINConv(
                Sequential(
                    Linear(dim_h, dim_h),
                    BatchNorm1d(dim_h),
                    ReLU(),
                    Linear(dim_h, dim_h),
                    ReLU()
                )
            ))

        # Output layer
        self.lin_out = Linear(dim_h, 1)

    def forward(self, x, edge_index, batch):
        # Apply GIN layers
        for conv in self.layers:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Graph-level readout (sum pooling)
        x = global_add_pool(x, batch)

        # Predict scalar value
        out = self.lin_out(x)
        return out.squeeze(-1)  # Shape: [batch_size]

# ============================================================
# 3️⃣ Training Function
# ============================================================
def train(model, loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0

    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()

        # Forward pass
        pred = model(data.x, data.edge_index, data.batch)
        loss = criterion(pred, data.y.view(-1))

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.num_graphs

    return total_loss / len(loader.dataset)

# ============================================================
# 4️⃣ Evaluation Function (MAE metric)
# ============================================================
@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate model using Mean Absolute Error (MAE)"""
    model.eval()
    total_mae = 0

    for data in loader:
        data = data.to(device)
        pred = model(data.x, data.edge_index, data.batch)
        mae = F.l1_loss(pred, data.y.view(-1), reduction='sum')
        total_mae += mae.item()

    return total_mae / len(loader.dataset)

# ============================================================
# 5️⃣ Complete Training Pipeline
# ============================================================
def train_gin_regression(
    model,
    train_loader,
    val_loader,
    test_loader,
    device,
    epochs=400,
    lr=0.01,
    weight_decay=0.0,
    patience=10,
    save_path='best_gin_220hidden_model.pt'
):
    """
    Full training loop with early stopping and checkpointing
    """
    # Setup
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20)
    criterion = torch.nn.MSELoss()

    best_val_mae = float('inf')
    patience_counter = 0

    # Resume from checkpoint if exists
    if os.path.exists(save_path):
        print(f"🔁 Loading checkpoint from {save_path}")
        model.load_state_dict(torch.load(save_path, map_location=device))
        print("✅ Checkpoint loaded successfully!\n")

    print("🚀 Starting training...\n")
    print(f"{'Epoch':<6} {'Train Loss':<12} {'Val MAE':<10} {'LR':<10} {'Status'}")
    print("=" * 60)

    for epoch in range(1, epochs + 1):
        # Training
        train_loss = train(model, train_loader, optimizer, criterion, device)

        # Validation
        val_mae = evaluate(model, val_loader, device)

        # Learning rate scheduling
        #scheduler.step(val_mae)

        # Check for improvement
        status = ""
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
            status = "💾 SAVED"
            patience_counter = 0
        else:
            patience_counter += 1

        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"{epoch:<6} {train_loss:<12.4f} {val_mae:<10.4f} {current_lr:<10.6f} {status}")

        # Early stopping
        if patience_counter >= patience:
            print(f"\n⏹️  Early stopping triggered at epoch {epoch}")
            break

    # Load best model and test
    print("\n" + "=" * 60)
    print("📊 Final Evaluation on Test Set")
    print("=" * 60)

    model.load_state_dict(torch.load(save_path, map_location=device))
    test_mae = evaluate(model, test_loader, device)

    print(f"✅ Best Val MAE:  {best_val_mae:.4f}")
    print(f"🎯 Test MAE:      {test_mae:.4f}")
    print("=" * 60)

    return model, test_mae

# ============================================================
# 6️⃣ Main Execution
# ============================================================
if __name__ == "__main__":
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}\n")

    # Initialize model
    model = GIN(
        in_dim=train_dataset.num_features,
        dim_h=220,           # Hidden dimension (paper uses 96)
        num_layers=6,       # Number of GIN layers
        dropout=0.5
    ).to(device)

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🔧 Model Architecture:")
    print(f"   Parameters: {total_params:,}")
    print(f"   Hidden dim: 210")
    print(f"   Layers: 6\n")

    # Train model
    trained_model, test_mae = train_gin_regression(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=400,
        lr=0.0005,
        weight_decay=0.00001,
        patience=300,
        save_path = 'best_gin_220hidden_model.pt'
    )

    print(f"\n✨ Training completed! Best model saved.")
