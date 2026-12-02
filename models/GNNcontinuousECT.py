import torch
import torch.nn as nn
import torch_geometric.nn as pyg_nn
from dect.nn import ECTConfig, ECTLayer

from models.baseGraphModel import BaseGraphModel  # adjust to wherever BaseGraphModel lives

# ---- clECT blackbox pieces: adjust these imports to wherever they live ----
from models.clECT import lcECTLayer, get_k_bfs_subgraphs  # noqa
from utils.utility import generate_uniform_directions  # noqa
# ---------------------------------------------------------------------------


class GNNclECT(BaseGraphModel):

    PE_MODES = ("clect", "dect_layer", "dect_input", "none")

    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_channels,
        num_layers,
        conv_name="GCNConv",
        pe_mode="clect",
        pool="add",
        bfs_k=3,
        legacy_pe_sharing=False,
        **kwargs,
    ):
        if pe_mode not in self.PE_MODES:
            raise ValueError(f"pe_mode must be one of {self.PE_MODES}, got {pe_mode!r}")
        if pool not in ("add", "mean"):
            raise ValueError("pool must be 'add' or 'mean'")
        assert num_layers >= 2, "same assumption as the original GNNclECT"
        per_layer = pe_mode in ("clect", "dect_layer")

        # base class iterates ect_hops, so it must be a list
        hops = kwargs.get("ect_hops", [1])
        kwargs["ect_hops"] = [hops] if isinstance(hops, int) else list(hops)
        kwargs.setdefault("ect_normalize_by_graph", False)

        num_thetas = kwargs.pop("num_thetas", None)
        pe_dim = None
        if per_layer:
            # original GNNclECT used `pos_enc_dim` as the width of the per-layer PE
            pe_dim = kwargs.get("pos_enc_dim") or kwargs.get("ect_embed_dim")
            if not pe_dim:
                raise ValueError("per-layer PE modes need pos_enc_dim (or ect_embed_dim)")
            kwargs["ect_embed_dim"] = pe_dim  # used by the dect projection layers
            kwargs["use_pos_enc"] = False  # dataset PE not supported in per-layer modes (as in the original)
            kwargs["use_ect"] = False  # we drive the ECT ourselves, base must not build its input-level one
            init_dirs = kwargs.pop("ect_directions", None)
            if num_thetas is None and init_dirs is not None:
                num_thetas = init_dirs.shape[1]
            if num_thetas is None:
                raise ValueError("per-layer PE modes need num_thetas (or ect_directions)")
        else:
            kwargs["use_ect"] = pe_mode == "dect_input"
            if pe_mode == "dect_input" and kwargs.get("ect_directions") is None:
                raise ValueError("pe_mode='dect_input' needs ect_directions (same as the existing dect pipeline)")

        super().__init__(in_channels, out_channels, **kwargs)

        self.pe_mode = pe_mode
        self.pool = pool
        self.bfs_k = bfs_k
        self.pe_dim = pe_dim
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.conv_name = conv_name
        self._rng = None

        feat_dim = hidden_channels - pe_dim if per_layer else hidden_channels
        assert feat_dim > 0, "hidden_channels must be > pe_dim"

        if conv_name == "GCNConv":
            Conv = pyg_nn.GCNConv
        elif conv_name == "GATConv":
            Conv = pyg_nn.GATConv
        elif conv_name == "GINConv":
            Conv = lambda i, o: pyg_nn.GINConv(nn.Sequential(nn.Linear(i, o), nn.ReLU()))
        else:
            raise ValueError("select valid GNN")

        # Module creation order matches the original (so seeded init is comparable)
        self.mlp_in = nn.Sequential(nn.Linear(self.num_feat_1st_layer, feat_dim), nn.ReLU())

        self.convs = nn.ModuleList([Conv(hidden_channels, feat_dim) for _ in range(num_layers - 1)])
        self.convs.append(Conv(hidden_channels, out_channels))

        self.mlps = nn.ModuleList()
        for _ in range(num_layers - 1):
            if conv_name != "GINConv":
                self.mlps.append(nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.ReLU()))
            else:
                self.mlps.append(nn.Identity())

        if per_layer:
            # Original built num_layers-1 encoders but used num_layers PE sites, so the last
            # encoder was applied twice with shared weights. Default here: one encoder per site.
            n_pe = num_layers - 1 if legacy_pe_sharing else num_layers
            self._pe_slots = [min(i, n_pe - 1) for i in range(num_layers)]
            self.num_thetas = num_thetas

            v = torch.as_tensor(
                generate_uniform_directions(num_thetas=num_thetas, d=feat_dim, seed=42, device="cpu"),
                dtype=torch.float32,
            ).detach().clone()

            if pe_mode == "clect":
                self.pe_encoders = nn.ModuleList([lcECTLayer(feat_dim, pe_dim) for _ in range(n_pe)])
                # shared across layers, as in the original; buffer so .to(device)/state_dict work
                if self.learn_directions:
                    self.v = nn.Parameter(v)
                else:
                    self.register_buffer("v", v)
            else:  # dect_layer
                assert len(self.ect_hops) == 1, "dect_layer supports one neighborhood size per layer"
                if v.shape == (num_thetas, feat_dim) and v.shape != (feat_dim, num_thetas):
                    v = v.T.contiguous()  # dect expects (d, num_thetas)
                if v.shape != (feat_dim, num_thetas):
                    raise ValueError(f"directions must be ({feat_dim}, {num_thetas}), got {tuple(v.shape)}")
                self.ect_directions = v  # read by base-class _build_ect_embed_layer
                cfg = ECTConfig(
                    ect_type=self.ect_type,
                    resolution=self.ect_resolution,
                    scale=self.ect_scale,
                    radius=self.ect_radius,
                    normalized=self.ect_normalize_after,
                    fixed=not self.learn_directions,
                )
                self.pe_ect_layers = nn.ModuleList([ECTLayer(cfg, v=v.clone()) for _ in range(n_pe)])
                self.pe_embed_layers = nn.ModuleList([self._build_ect_embed_layer() for _ in range(n_pe)])

        self.out_mlp = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
        )

        self._print(
            f"GNNclECT(pe_mode={pe_mode}, pool={pool}): {num_layers} layers, hidden {hidden_channels}, "
            f"pe_dim {pe_dim}, first-layer in {self.num_feat_1st_layer}"
        )

    # ------------------------------------------------------------------ helpers
    def _get_rng(self, device):
        if self._rng is None or self._rng.device != device:
            self._rng = torch.Generator(device=device).manual_seed(42)
        return self._rng

    def _bfs(self, x, e_index, ptr):
        # original: min(k, smallest graph in the batch), computed via data.to_data_list() every forward
        if ptr is not None:
            k = min(self.bfs_k, int((ptr[1:] - ptr[:-1]).min()))
        else:
            k = min(self.bfs_k, x.shape[0])
        return get_k_bfs_subgraphs(x.shape[0], e_index, k, rng=self._get_rng(x.device))

    def _pe(self, i, x, e_index, ptr, batch, subgraph_info, bfs):
        s = self._pe_slots[i]
        if self.pe_mode == "clect":
            bfs_e_index, subgraphs = bfs
            return self.pe_encoders[s](x, self.v, e_index, bfs_e_index, subgraphs)
        layer = self.pe_ect_layers[s]
        feats = self._compute_lect_batch_wise(
            x, e_index, ptr, ect_layer=[layer], batch=batch, subgraph_info=subgraph_info
        )
        return self.pe_embed_layers[s](feats[0], directions=layer.v)

    # ------------------------------------------------------------------ forward
    def forward(
        self, x, e_index, ptr=None, batch=None, subgraph_info=None, pos_enc=None, coords4ect=None, **kwargs
    ):
        # No-op unless pe_mode == "dect_input" (or base-class pos-enc is on in a non per-layer mode)
        x = self._common_initial_forward(
            x, e_index, coords4ect=coords4ect, ptr=ptr, batch=batch, subgraph_info=subgraph_info, pos_enc=pos_enc
        )
        per_layer = self.pe_mode in ("clect", "dect_layer")
        bfs = self._bfs(x, e_index, ptr) if self.pe_mode == "clect" else None

        x = self.mlp_in(x)
        for i in range(self.num_layers - 1):
            if per_layer:
                x = torch.cat([x, self._pe(i, x, e_index, ptr, batch, subgraph_info, bfs)], dim=-1)
            x = self.mlps[i](x)
            x = self.convs[i](x, e_index)

        if per_layer:
            x = torch.cat([x, self._pe(self.num_layers - 1, x, e_index, ptr, batch, subgraph_info, bfs)], dim=-1)
        x = self.convs[-1](x, e_index)
        x = self.out_mlp(x)

        if self.pool == "mean":
            # BaseLineModel will global_add_pool; pre-dividing by graph size makes that a mean pool
            if batch is None:
                return x / x.shape[0]
            counts = torch.bincount(batch).to(x.dtype)
            x = x / counts[batch].unsqueeze(-1)
        return x
