import torch
from torch import nn
from utils.continuous_delta_ect import compute_continuous_delta_ect_edges
import torch_geometric
# todo get direction init for learned directions
from dect.directions import generate_uniform_directions
from torch_geometric.nn import global_mean_pool

import torch.nn.functional as F

from utils.utility import ECTembedMethod, ECTtype, build_neigh_batch, maxL2_graph_norm

def masked_lse(x, mask, t, dim=1):
    """
    x: d_1, d_2, ... d_n
    mask: d_1, ..., d_{n-1}
    """

    assert not (x.isnan() | (x == float("-inf"))).any(), f"x must not contain -inf or nan: {(x == float('-inf')).sum().item()}, {x.isnan().sum().item()}, of {x.numel()}:{x.shape} elements"
    m = mask.unsqueeze(-1)
    z = (x / t).masked_fill(~m, float("-inf"))
    z = z.masked_fill((z == float("-inf")).all(dim=dim,keepdim=True), 0)

    n = m.sum(dim).clamp(min=1).to(x.dtype)
    out = t * (torch.logsumexp(z, dim) - n.log())
    assert not (out.isnan() | (out == float("-inf"))).any(), f"out must not contain -inf or nan: {(out == float('-inf')).sum().item()}, {out.isnan().sum().item()}, of {out.numel()}:{out.shape} elements"
    return out



@torch.no_grad() # no gradient is induced here, all operations are discrete
def get_k_bfs_subgraphs(num_nodes, edge_index, k, rng=torch.Generator().manual_seed(42)):
    """
    num_nodes: int | obsvious;
    edge_index: 2, E | obvious;
    k: int| the output neighborhood size;

    expectation: size(smallest_connected_component(V,E)) <= k | behavior is undefined if not

    returns:
        neighborhoods: num_nodes, K
        subgraph_edges: list | len = num_nodes, each edge_index tensor index the respective tensor in neighborhoods
    """

    device = edge_index.device

    self_loops = torch.arange(num_nodes, device=device)[None,:].repeat(2, 1)
    adj_edges = torch.cat([edge_index, self_loops], dim=1)
    values = torch.ones(adj_edges.size(1), device=device)
    adj = torch.sparse_coo_tensor(adj_edges, values, (num_nodes, num_nodes)).coalesce()
    visited = torch.eye(num_nodes, dtype=torch.bool, device=device)
    # save distances, set dist to max distances for later topk
    hop_dist = torch.full((num_nodes, num_nodes), k, dtype=torch.long, device=device)
    hop_dist.fill_diagonal_(0)
    frontier = visited.float()
    for i in range(k):
        reach = torch.sparse.mm(adj, frontier.t()).t() > 0
        newly_reached = reach & ~visited
        if not newly_reached.any():
            break
        hop_dist[newly_reached] = i+1
        visited |= newly_reached
        frontier = visited.float()
    hop_dist = hop_dist.float() + torch.randn(size=hop_dist.shape, device=device, generator=rng) * 0.1

    neighborhoods = torch.topk(hop_dist, k, dim=1, largest=False).indices # topk not being determistic is good, if we want to be truely random we can add a sufficently small random matrix to break ties randomly
    # produce each mask
    edge_mask = ((neighborhoods[: ,None, :] == edge_index[0][None, :, None]).any(dim=2) & (neighborhoods[:, None, :] == edge_index[1][None, :, None]).any(dim=2))
    subgraph_edges = [edge_index[:, edge_mask[i]] for i in range(num_nodes)]

    # new reindex so that each edge_index actually indexes it's nbh rather than the original [num_nodes]
    # we can use a sparse tensor of neighborhoods to build an index, which we gather onto the edge index so that are e_indices index the right thing`
    values = torch.arange(k, device=device)[None, :].expand(num_nodes, -1)
    dim0_index = torch.arange(num_nodes, device=device)[:, None].expand(-1, k)
    nbh_indices = torch.stack([dim0_index, neighborhoods],dim=-1).reshape(-1, 2).T
    nbh_index_sparse = torch.sparse_coo_tensor(nbh_indices, values.flatten(), (num_nodes, num_nodes), device=device).coalesce().to_dense() # since spatial is already O(num_nodes**2) we can simply make this dense

    subgraph_edges = [torch.gather(nbh_index_sparse[i][None,:].expand(2,-1),1,e_i) for i,e_i in enumerate(subgraph_edges)]
    return neighborhoods, subgraph_edges






class lcECTLayer(nn.Module):
    def __init__(self, in_channels, out_channels, num_tf_layers=2, num_conv_layers=2):
        super(lcECTLayer, self).__init__() # add pe size to num_layers???
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mlp_project = nn.Sequential(nn.Linear(2, out_channels), nn.ReLU())
        self.include_dir_mlp = nn.Linear(out_channels + in_channels, out_channels)
        self.keys = nn.ModuleList([nn.Linear(out_channels, out_channels) for _ in range(num_tf_layers)])
        self.queries = nn.ModuleList([nn.Linear(out_channels, out_channels) for _ in range(num_tf_layers)])
        self.values = nn.ModuleList([nn.Linear(out_channels, out_channels) for _ in range(num_tf_layers)])
        self.ln1 = nn.ModuleList([nn.LayerNorm((out_channels,)) for _ in range(num_tf_layers)])
        self.ln2 = nn.ModuleList([nn.LayerNorm((out_channels,)) for _ in range(num_tf_layers)])
        self.tf_mlp = nn.ModuleList([nn.Linear(out_channels, out_channels) for _ in range(num_tf_layers)])
        self.num_tf_layers = num_tf_layers

        self.conv = nn.ModuleList([nn.Conv1d(out_channels, out_channels, 3, padding="valid") for _ in range(num_conv_layers)]) # padding = 0 for our circular padding trick
        self.bn = nn.ModuleList([nn.BatchNorm1d(out_channels) for _ in range(num_conv_layers)]) # padding = 0 for our circular padding trick
        self.num_conv_layers= num_conv_layers
        self.lse_temp1 = nn.Parameter(torch.tensor(1.0))
        self.lse_temp2 = nn.Parameter(torch.tensor(1.0))
        self.out_mlp = nn.Sequential(nn.Linear(out_channels, out_channels), nn.ReLU(), nn.Linear(out_channels, out_channels))

    def forward(self, x, v, e_index, bfs_index, subgraph_e_indices):
        # x: num_nodes, D | ;
        # v : D, num_dirs | ;
        # e_index: 2, E | torch geometric;
        # bfs_index: num_nodes, k |;
        # subgraph_edge_indices: List[tensor] | for all subset in subgraph_edge_indices, subset.shape==2,E_subset, where E_subset <= E where the actual values index the positions of nodes in bfs_index

        # new x
        bfs_batches = torch.arange(bfs_index.shape[0],device=bfs_index.device)[:, None].broadcast_to(bfs_index.shape)
        bfs_batches_flat = bfs_batches.flatten() # num_nodes * k
        bfs_index_flat = bfs_index.flatten()

        # need a partial injective function from [num_nodes]^2 \to [num_bfs_nodes], defined at (n_1, n_2) if n_2 in bfs_index[n_1]
        bfs_index_to_all_bfs_node = torch.arange(bfs_index.shape[0] * bfs_index.shape[1],device=bfs_index.device).reshape(*bfs_index.shape) #bfs_index + bfs_batches * bfs_batches.shape[1] #
        subgraph_tensors = [torch.gather(bfs_index_to_all_bfs_node[i][None, :].expand(2, -1), 1, subgraph_e_index) for i, subgraph_e_index in enumerate(subgraph_e_indices)]

        bfs_e_index = torch.cat(subgraph_tensors, dim=1)

        bfs_x = torch.gather(x, 0, bfs_index_flat[:, None].expand(-1, x.shape[1])) # bfs_x[i, j] = x[bfs_index[i][j]][j] # num_nodes * k, D

        bfs_x = maxL2_graph_norm(bfs, bfs_index_flat) # norm out each graph 
        """Continuous delta ECT for graphs.
        # TODO: at some point I may need to abandon the use of this and create my own continuous ECT function. For now I just want the proof of concept to work

        Args:
            x:          Node feature matrix [N, D].
            edge_index: Edge index [2, E] in torch-geometric format.
            v:          Direction matrix [D, num_dirs].
            faces:      Optional face index tensor [3, F] for triangle meshes.
            index:      Optional batch vector [N].
            sort:       If True, sort nodes by ascending threshold per direction.

        Returns:
            [2, N_active, num_dirs] (single graph) or list of [2, N_b_active, num_dirs] (batch).
            Row 0: filtration threshold (projection of the node)
            Row 1: ECT delta (delta = #vertices - #edges + #faces attributed to this node)
            Nodes with delta == 0 in all directions are masked out.
        """


        list_ect_reps = compute_continuous_delta_ect_edges(bfs_x, bfs_e_index, v, index=bfs_batches_flat)

        # add F.pad below # TODO: remove F.pad and make padding work with function
        N_active_sizes = torch.tensor([ect_reps.shape[1] for ect_reps in list_ect_reps], device = bfs_x.device)

        max_dim = N_active_sizes.max().item()
        mask = torch.arange(max_dim, device=N_active_sizes.device)[None, :] < N_active_sizes[:, None] # B, N_padded

        padded_list_ect_reps = [F.pad(ect_reps, (0,0, 0,max_dim-ect_reps.shape[1], 0,0), mode="constant", value=0.0) for ect_reps in list_ect_reps]

        padded_ect_reps = torch.stack(padded_list_ect_reps, dim=0) # num_nodes,
        # then we need to turn (num_nodes, 2, N_padded_active, num_dirs) into num_nodes, out_channels
        padded_ect_reps = padded_ect_reps.movedim(1,3) # num_nodes, N_padded, num_dirs, 2
        padded_ect_reps = padded_ect_reps.movedim(1,2) # num_nodes, num_dirs, N_padded, num_dirs, 2
        tokens = self.mlp_project(padded_ect_reps)

        assert not tokens.isnan().any(), "x_pe pre trasnformer is nan; this is a new error"

        for i in range(self.num_tf_layers):
        # TODO: move this out at some point
            scaled_tokens = self.ln1[i](tokens)
            tokens = tokens + F.scaled_dot_product_attention(self.queries[i](scaled_tokens), self.keys[i](scaled_tokens), self.values[i](scaled_tokens), attn_mask=mask[:,None,:,None] & mask[:, None, None, :]) # num_nodes, num_dirs, n_padded, out_channels
            tokens = tokens + self.tf_mlp[i](F.relu(self.ln2[i](tokens)))

        assert not tokens.isnan().any(), "x_pe post transformer is nan"

        x_pe = masked_lse(tokens, mask[:,None,:], F.softplus(self.lse_temp1) + 1e-6, dim=2) # num_nodes, num_dirs, out_channels

        x_pe = x_pe.movedim(2,1)  # num_nodes, out_channels, num_dirs # for 1d conv

        assert not x_pe.isnan().any(), "x_pe pre circ padding lse1 is nan"

        for i in range(self.num_conv_layers):
            x_pe = self.bn[i](x_pe)
            circ_padded = torch.cat([x_pe[:,:,-1:], x_pe, x_pe[:,:,:1]], dim=2) # B, C, width+2| padding=0 reduces final dim to og width
            x_pe = F.relu(x_pe + self.conv[i](circ_padded))

        assert not x_pe.isnan().any(), "x_pe pre lse2 is nan"

        x_pe = masked_lse(x_pe, torch.ones(*x_pe.shape[:-1], dtype=torch.bool, device=x_pe.device), F.softplus(self.lse_temp2) + 1e-6, dim=2) # num_nodes, out_channels

        x_pe = self.out_mlp(x_pe)

        assert not x_pe.isnan().any(), "final x_pe is nan"

        return x_pe

