# GraphAnalysis

This repository contains implementations and experiments for multiple Graph Neural Network (GNN) architectures, including **GIN**, **Graphormer**, **SWL (Subgraph-based GNN)**, and **Subgraphormer**, evaluated on molecular datasets such as **ZINC** and **QM9**.

---

## Part 1: Environment Setup

To ensure compatibility across all models (SWL, GIN, Subgraphormer, Graphormer) and datasets (ZINC, QM9), follow the steps below.

### 1. Core Framework (PyTorch + CUDA 11.1)

Install the required PyTorch version:

```bash
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 \
  -f https://download.pytorch.org/whl/torch_stable.html
```

---

### 2. PyTorch Geometric (PyG) Dependencies

These packages **must exactly match** the PyTorch version above:

```bash
pip install torch-scatter==2.0.8 \
  -f https://data.pyg.org/whl/torch-1.9.0+cu111.html

pip install torch-sparse==0.6.11 \
  -f https://data.pyg.org/whl/torch-1.9.0+cu111.html

pip install torch-cluster==1.5.9 \
  -f https://data.pyg.org/whl/torch-1.9.0+cu111.html

pip install torch-spline-conv==1.2.1 \
  -f https://data.pyg.org/whl/torch-1.9.0+cu111.html

pip install torch-geometric==1.7.2
```

---

### 3. Utility Libraries

General-purpose libraries for data handling, logging, and experiment tracking:

```bash
pip install tqdm numpy pandas easydict pyyaml ogb googledrivedownloader wandb
```

---

## Part 2: Execution Instructions

Before running any commands, open your terminal at the **root directory of the project** (inside the `GraphAnalysis` folder).

All inputs and datasets are pre-configured within the scripts and configuration files.

---

### 1. GIN

Navigate to the GIN directory and run the script for the desired dataset.

**Access folder:**

```bash
cd GIN
```

**Run ZINC:**

```bash
python gin_zinc_main.py
```

**Run QM9:**

```bash
python gin_qm9_main.py
```

**Note (ZINC_12K):**
If local execution fails, use the Google Colab version:

[https://colab.research.google.com/drive/16oTKDT32jjB0Wb4wwxG3mCHgbvstqpZN?usp=sharing](https://colab.research.google.com/drive/16oTKDT32jjB0Wb4wwxG3mCHgbvstqpZN?usp=sharing)

---

### 2. Graphormer

Run the standard Graphormer implementation as follows.

**Access folder:**

```bash
cd graphormer_zinc
```

**Run model:**

```bash
python testing.py
```

---

### 3. SWL GNN (Subgraph-based GNN)

Navigate to the SWL directory and execute the model.

**Access folder:**

```bash
cd SWL
```

**Example execution command:**

```bash
python main_zinc.py \
  --dir 'zinc' \
  --outdir './checkpoints' \
  --model SSWL_P \
  --subset \
  --max_dis 5 \
  --epochs 400 \
  --wd 0 \
  --seed 1 \
  --lr 0.0005
```

**Notes:**

* `--dir` specifies the dataset location.
* `--outdir` specifies where model checkpoints are saved.

**Run QM9:**
Use `python main_qm9.py` with similar arguments for multi-task regression.

---

### 4. Subgraphormer

Dataset and model selection are controlled via a configuration file.

**Access folder:**

```bash
cd Subgraphormer
```

**Configuration file path:**

```text
GraphAnalysis/Subgraphormer/config/config.yaml
```

#### Parameters to Edit (`config.yaml`)

**Dataset selection:**

```yaml
data:
  name: QM9
```

Options:

* zinc
* QM9
* ogbg-molesol
* ogbg-molhiv
* ogbg-molpcba
* ogbg-moltox21

**Model selection:**

```yaml
model:
  model_name: Subgraphormer_PE
```

Options:

* Subgraphormer
* Subgraphormer_PE

**Run model:**

```bash
python main.py
```
