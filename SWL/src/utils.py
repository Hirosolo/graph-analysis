import torch
import torch_geometric as pyg
from torch import Tensor
from torch_geometric.data import Data
import torch_scatter as pys


def subgraph(scheme):

    uv = "uv" in scheme
    uu = "uu" in scheme
    vv = "vv" in scheme

    def call(graph):

        N = graph.num_nodes
        node = torch.arange(N)

        adj = pyg.utils.to_dense_adj(graph.edge_index, max_num_nodes=N).squeeze(0)

        spd = torch.where(
            ~torch.eye(N, dtype=bool) & (adj == 0),
            torch.full_like(adj, float("inf")),
            adj
        )

        for k in range(N):
            spd = torch.minimum(spd, spd[:, [k]] + spd[[k], :])

        out = {
            "x": graph.x,
            "d": spd.long().flatten(),
            "y": graph.y,
        }

        if uv:
            out["index_uv"] = torch.stack((node, node))

        if uu:
            out["index_uu"] = torch.stack(torch.broadcast_tensors(node, node))

        if vv:
            out["index_vv"] = torch.stack(torch.broadcast_tensors(node, node))

        return Data(**out)

    return call


def aggregate(graph, agg, encode=None):
    dst, src = graph[f"index_{agg}"]
    message = torch.index_select(graph.x, dim=0, index=src)
    if encode is not None:
        message = encode(message, graph.get(f"attrs_{agg}", None))
    return pys.scatter(message, dim=0, index=dst, dim_size=len(graph.x))
