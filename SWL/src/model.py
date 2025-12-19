import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn

from .utils import aggregate


# ---------------------------------------------------------------------------- #
#                             BASIC BUILDING BLOCKS                             #
# ---------------------------------------------------------------------------- #

class NormReLU(nn.Sequential):
    def __init__(self, dim: int):
        super().__init__()
        self.add_module("bn", nn.BatchNorm1d(dim))
        self.add_module("relu", nn.ReLU())


class MLP(nn.Sequential):
    def __init__(self, idim, odim, hdim=None, norm=True):
        super().__init__()
        hdim = hdim or idim
        self.add_module("lin1", nn.Linear(idim, hdim))
        self.add_module("act1", NormReLU(hdim) if norm else nn.ReLU())
        self.add_module("lin2", nn.Linear(hdim, odim))


# ---------------------------------------------------------------------------- #
#                               ATOM EMBEDDING                                 #
# ---------------------------------------------------------------------------- #

class Atom(nn.Module):
    """
    QM9: node features float → use Linear, NOT AtomEncoder.
    SSWL: distance embedding is NOT added to node.x
    """

    def __init__(self, input_dim, hidden_dim, max_dis, encode=True):
        super().__init__()

        self.node_embed = nn.Linear(input_dim, hidden_dim)

        self.encode = encode
        if encode:
            self.dis_embed = nn.Embedding(max_dis + 1, hidden_dim)
        else:
            self.dis_embed = None

    def forward(self, batch):
        # Node embedding (correct for QM9)
        batch.x = self.node_embed(batch.x)
        return batch


# ---------------------------------------------------------------------------- #
#                               BOND ENCODER (QM9)                             #
# ---------------------------------------------------------------------------- #

class Bond(nn.Module):
    """
    QM9 edge_attr are floats → use Linear.
    """

    def __init__(self, dim):
        super().__init__()
        self.edge_mlp = nn.LazyLinear(dim)

    def forward(self, message, attrs):
        if attrs is None:
            return F.relu(message)
        return F.relu(message + self.edge_mlp(attrs))


# ---------------------------------------------------------------------------- #
#                             AGGREGATION OPERATOR                              #
# ---------------------------------------------------------------------------- #

def Agg(scheme, gin=True):

    class Layer(nn.Module):

        def __init__(self, idim, odim):
            super().__init__()

            # eps for GIN-style base update
            self.eps = nn.ParameterDict({
                agg: nn.Parameter(torch.zeros(1))
                for agg in scheme
            })

            # only L operators have edge encoders
            self.enc = nn.ModuleDict({
                agg: Bond(idim)
                for agg in scheme if "L" in agg
            })

            self.mlp = nn.ModuleDict({
                agg: MLP(idim, odim)
                for agg in scheme
            })

            self.nr = NormReLU(odim)

        def aggregate_once(self, agg, batch):
            msg = aggregate(
                batch,
                agg,
                self.enc[agg] if agg in self.enc else None
            )

            base = batch.x * (1 + self.eps[agg]) if gin else 0
            return self.mlp[agg](base + msg)

        def forward(self, batch):
            batch.x = self.nr(sum(self.aggregate_once(a, batch) for a in scheme))
            return batch

    return Layer


# ---------------------------------------------------------------------------- #
#                                   POOLING                                    #
# ---------------------------------------------------------------------------- #

class Pool(nn.Module):
    def __init__(self, idim, odim):
        super().__init__()
        self.predict = MLP(idim, odim, hdim=idim * 2, norm=False)

    def forward(self, batch):
        pooled = gnn.global_mean_pool(batch.x, batch.batch)
        return self.predict(pooled)


# ---------------------------------------------------------------------------- #
#                                     GNN                                       #
# ---------------------------------------------------------------------------- #

class GNN(nn.Module):
    """
    Full SSWL for QM9
    """

    def __init__(self, input_dim, hidden_dim, odim, max_dis, encode, As):
        super().__init__()

        self.atom = Atom(input_dim, hidden_dim, max_dis, encode)

        layers = []
        dim = hidden_dim
        for A, outdim in As:
            layers.append(A(dim, outdim))
            dim = outdim

        self.layers = nn.ModuleList(layers)
        self.pool = Pool(dim, odim)

    def forward(self, batch):
        batch = self.atom(batch)

        for layer in self.layers:
            batch = layer(batch)

        return self.pool(batch)

