import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch


@dataclass
class DualHypergraphStructure:
    num_nodes: int
    num_edges: int
    src_idx: torch.Tensor
    dst_idx: torch.Tensor
    h_edge_idx: torch.Tensor
    h_node_idx: torch.Tensor
    d_e_inv: torch.Tensor
    edge_attr: Optional[torch.Tensor] = None


def build_dual_hypergraph_from_edges(
    num_nodes: int,
    src_nodes: Sequence[int],
    dst_nodes: Sequence[int],
    distances: Sequence[float],
    top_k: int = 8,
    eps: float = 1e-6,
    include_edge_attr: bool = True,
    ignore_self_loops: bool = False,
) -> DualHypergraphStructure:
    if not (len(src_nodes) == len(dst_nodes) == len(distances)):
        raise ValueError("src_nodes, dst_nodes, and distances must have identical length.")

    filtered_src: List[int] = []
    filtered_dst: List[int] = []
    filtered_dist: List[float] = []
    for u, v, d in zip(src_nodes, dst_nodes, distances):
        u_int, v_int = int(u), int(v)
        if not (0 <= u_int < num_nodes and 0 <= v_int < num_nodes):
            raise ValueError(f"Edge ({u_int}, {v_int}) out of range for num_nodes={num_nodes}.")
        if ignore_self_loops and u_int == v_int:
            continue
        if d < 0.0:
            continue
        filtered_src.append(u_int)
        filtered_dst.append(v_int)
        filtered_dist.append(float(d))

    if len(filtered_src) == 0:
        empty_long = torch.zeros(0, dtype=torch.long)
        empty_attr = torch.zeros((0, 1), dtype=torch.float32) if include_edge_attr else None
        return DualHypergraphStructure(
            num_nodes=num_nodes,
            num_edges=0,
            src_idx=empty_long,
            dst_idx=empty_long,
            h_edge_idx=empty_long,
            h_node_idx=empty_long,
            d_e_inv=torch.ones(num_nodes, dtype=torch.float32),
            edge_attr=empty_attr,
        )

    inv_dist_all = [1.0 / (d + eps) for d in filtered_dist]

    incident_by_node: List[List[int]] = [[] for _ in range(num_nodes)]
    for e_idx, (u, v) in enumerate(zip(filtered_src, filtered_dst)):
        incident_by_node[u].append(e_idx)
        if v != u:
            incident_by_node[v].append(e_idx)

    retained_set = set()
    for n in range(num_nodes):
        inc = incident_by_node[n]
        if len(inc) <= top_k:
            retained_set.update(inc)
        else:
            inc_sorted = sorted(inc, key=lambda idx: (-inv_dist_all[idx], idx))
            retained_set.update(inc_sorted[:top_k])

    retained_indices = sorted(retained_set)
    num_edges = len(retained_indices)

    src_list = [filtered_src[idx] for idx in retained_indices]
    dst_list = [filtered_dst[idx] for idx in retained_indices]
    dist_list = [filtered_dist[idx] for idx in retained_indices]

    src_idx = torch.tensor(src_list, dtype=torch.long)
    dst_idx = torch.tensor(dst_list, dtype=torch.long)

    h_edge_list: List[int] = []
    h_node_list: List[int] = []
    for m, (u, v) in enumerate(zip(src_list, dst_list)):
        h_edge_list.append(m)
        h_node_list.append(u)
        if v != u:
            h_edge_list.append(m)
            h_node_list.append(v)

    h_edge_idx = torch.tensor(h_edge_list, dtype=torch.long)
    h_node_idx = torch.tensor(h_node_list, dtype=torch.long)

    d_e = torch.zeros(num_nodes, dtype=torch.float32)
    d_e.scatter_add_(0, h_node_idx, torch.ones_like(h_node_idx, dtype=torch.float32))
    d_e_inv = 1.0 / d_e.clamp(min=1.0)

    edge_attr: Optional[torch.Tensor] = None
    if include_edge_attr:
        raw_dist = torch.tensor(dist_list, dtype=torch.float32)
        inv_dist = 1.0 / (raw_dist + 1.0)
        if num_edges > 1 and inv_dist.std() > eps:
            inv_dist = (inv_dist - inv_dist.mean()) / (inv_dist.std() + eps)
        edge_attr = inv_dist.unsqueeze(-1)

    return DualHypergraphStructure(
        num_nodes=num_nodes,
        num_edges=num_edges,
        src_idx=src_idx,
        dst_idx=dst_idx,
        h_edge_idx=h_edge_idx,
        h_node_idx=h_node_idx,
        d_e_inv=d_e_inv,
        edge_attr=edge_attr,
    )


def build_top_k_dual_hypergraph(
    dist_matrix: torch.Tensor,
    top_k: int = 8,
    eps: float = 1e-6,
    include_edge_attr: bool = True,
    ignore_self_loops: bool = True,
) -> DualHypergraphStructure:
    if dist_matrix.ndim != 2 or dist_matrix.shape[0] != dist_matrix.shape[1]:
        raise ValueError(
            f"dist_matrix must be square (N, N), got shape {tuple(dist_matrix.shape)}."
        )

    num_nodes = dist_matrix.shape[0]
    mat = dist_matrix.detach().cpu().float().clone()
    if ignore_self_loops:
        mat.fill_diagonal_(0.0)

    edge_coords = torch.nonzero(mat > 0, as_tuple=False)
    src_nodes = edge_coords[:, 0].tolist()
    dst_nodes = edge_coords[:, 1].tolist()
    distances = mat[edge_coords[:, 0], edge_coords[:, 1]].tolist()

    return build_dual_hypergraph_from_edges(
        num_nodes=num_nodes,
        src_nodes=src_nodes,
        dst_nodes=dst_nodes,
        distances=distances,
        top_k=top_k,
        eps=eps,
        include_edge_attr=include_edge_attr,
        ignore_self_loops=ignore_self_loops,
    )


def load_pems_dual_hypergraph(
    csv_path: Union[str, Path],
    num_nodes: int,
    id_filename: Optional[Union[str, Path]] = None,
    top_k: int = 8,
    eps: float = 1e-6,
    include_edge_attr: bool = True,
    ignore_self_loops: bool = False,
) -> DualHypergraphStructure:
    id_map: Optional[Dict[int, int]] = None
    if id_filename is not None and Path(id_filename).exists():
        with open(id_filename, "r", encoding="utf-8") as f:
            id_map = {int(line.strip()): idx for idx, line in enumerate(f) if line.strip()}

    src_nodes: List[int] = []
    dst_nodes: List[int] = []
    distances: List[float] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is not None and len(header) >= 3:
            try:
                u0, v0, c0 = int(header[0]), int(header[1]), float(header[2])
                if id_map is not None:
                    u0, v0 = id_map[u0], id_map[v0]
                src_nodes.append(u0)
                dst_nodes.append(v0)
                distances.append(c0)
            except (ValueError, KeyError):
                pass

        for row in reader:
            if not row or len(row) < 3:
                continue
            u, v, cost = int(row[0]), int(row[1]), float(row[2])
            if id_map is not None:
                if u not in id_map or v not in id_map:
                    continue
                u, v = id_map[u], id_map[v]
            src_nodes.append(u)
            dst_nodes.append(v)
            distances.append(cost)

    return build_dual_hypergraph_from_edges(
        num_nodes=num_nodes,
        src_nodes=src_nodes,
        dst_nodes=dst_nodes,
        distances=distances,
        top_k=top_k,
        eps=eps,
        include_edge_attr=include_edge_attr,
        ignore_self_loops=ignore_self_loops,
    )
