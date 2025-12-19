### 1. GIN (Graph Isomorphism Network)

* **Input**:
* Graph data containing atom features and adjacency lists (connectivity).
* Standard molecule datasets (ZINC or QM9).


* **Processing**:
* Uses the Graph Isomorphism operator to aggregate features from neighboring nodes.
* Applies a Multi-Layer Perceptron (MLP) to the aggregated features to update node representations.
* It is designed to be as powerful as the Weisfeiler-Lehman (WL) graph isomorphism test.


* **Output**:
* **ZINC**: A single scalar value representing the constrained solubility.
* **QM9**: A vector of 19 scalar values representing different chemical properties.


2. SWL GNN (Subgraph-based GNN)

* **Input**:
* Graph data and a distance encoding parameter (`--max_dis`) to define the subgraph range.
* Specific subgraph-defining layers (e.g., `uL`, `vL`, `vv`) passed via the `--model` flag.


* **Processing**:
* Constructs local subgraphs around nodes or edges based on the chosen architecture (e.g., SSWL, PSWL).
* **SSWL_P**: Specifically processes nodes and subgraphs using both local and global aggregation layers with distance-aware encodings.
* Uses `ReduceLROnPlateau` for adaptive learning rate scheduling during the training loop.


* **Output**:
* Regression predictions for molecular properties (1 task for ZINC; 19 tasks for QM9).



### 3. Graphormer

* **Input**:
* Graph data treated as a sequence of nodes for Transformer processing.
* Structural encodings (Centrality encoding, Spatial encoding, and Edge encoding) to capture graph topology.


* **Processing**:
* Applies a standard Transformer architecture (Self-Attention) to the graph nodes.
* The Spatial Encoding allows the model to understand the distance between nodes in the graph without explicit edges.


* **Output**:
* Graph-level property prediction.



### 4. Subgraphormer

* **Input**:
* Input graph and configuration parameters defined in `config.yaml`.
* Dataset selection (e.g., `ogbg-molesol`, `zinc`, `QM9`).


* **Processing**:
* Combines Subgraph-based GNNs with Transformer layers.
* **Subgraphormer_PE**: Adds Position Encodings (PE) to the subgraph features to improve the Transformer's ability to distinguish node positions within the subgraph.
* Aggregates subgraph representations into a global graph representation through attention mechanisms.


* **Output**:
* Property regression or classification based on the dataset selected in the configuration.