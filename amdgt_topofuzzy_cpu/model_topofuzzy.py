import dgl
import torch
import torch.nn as nn
import torch.nn.functional as fn

from model.graph_transformer_layer import GraphTransformerLayer


class TopologyGraphEncoder(nn.Module):
    def __init__(self, device, sim_dim, topo_dim, out_dim, n_layers, n_heads, dropout):
        super().__init__()
        self.device = device
        self.sim_linear = nn.Linear(sim_dim, out_dim)
        self.topo_mlp = nn.Sequential(
            nn.Linear(5, topo_dim),
            nn.ReLU(),
            nn.Linear(topo_dim, out_dim),
        )
        self.layers = nn.ModuleList(
            [
                GraphTransformerLayer(
                    out_dim,
                    out_dim,
                    n_heads,
                    dropout,
                    layer_norm=True,
                    batch_norm=False,
                    residual=True,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, graph):
        graph = graph.to(self.device)
        sim_feature = graph.ndata["sim"].float().to(self.device)
        topo_feature = graph.ndata["topo"].float().to(self.device)
        hidden = self.sim_linear(sim_feature) + self.topo_mlp(topo_feature)
        for layer in self.layers:
            hidden = layer(graph, hidden)
        return hidden


class ResidualHGTBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_ntypes, num_etypes, dropout):
        super().__init__()
        head_dim = hidden_dim // num_heads
        self.conv = dgl.nn.pytorch.conv.HGTConv(
            hidden_dim,
            head_dim,
            num_heads,
            num_ntypes,
            num_etypes,
            dropout,
        )
        self.residual = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph, hidden):
        updated = self.conv(
            graph,
            hidden,
            graph.ndata["_TYPE"],
            graph.edata["_TYPE"],
            presorted=True,
        )
        return self.norm(self.dropout(updated) + self.residual(hidden))


class GatedFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, first_view, second_view):
        gate_input = torch.cat(
            [
                first_view,
                second_view,
                first_view * second_view,
                torch.abs(first_view - second_view),
            ],
            dim=-1,
        )
        gate = torch.sigmoid(self.gate_mlp(gate_input))
        fused = gate * first_view + (1.0 - gate) * second_view
        return fused

    def l1_penalty(self):
        return sum(parameter.abs().sum() for parameter in self.gate_mlp.parameters())


class PairScoringHead(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        pair_dim = hidden_dim * 4
        self.layers = nn.Sequential(
            nn.Linear(pair_dim, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 2),
        )

    def forward(self, drug_embedding, disease_embedding, sample_index):
        drug_batch = drug_embedding[sample_index[:, 0]]
        disease_batch = disease_embedding[sample_index[:, 1]]
        pair_feature = torch.cat(
            [
                drug_batch,
                disease_batch,
                drug_batch * disease_batch,
                torch.abs(drug_batch - disease_batch),
            ],
            dim=-1,
        )
        return self.layers(pair_feature)


class TopoFuzzyHGTModel(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.args = args
        self.device = device
        self.fusion_dim = args.gt_out_dim
        self.hgt_hidden_dim = args.hgt_out_dim

        self.drug_encoder = TopologyGraphEncoder(
            device=device,
            sim_dim=args.drug_number,
            topo_dim=args.topo_dim,
            out_dim=args.gt_out_dim,
            n_layers=args.gt_layer,
            n_heads=args.gt_head,
            dropout=args.dropout,
        )
        self.disease_encoder = TopologyGraphEncoder(
            device=device,
            sim_dim=args.disease_number,
            topo_dim=args.topo_dim,
            out_dim=args.gt_out_dim,
            n_layers=args.gt_layer,
            n_heads=args.gt_head,
            dropout=args.dropout,
        )

        self.drug_feature_linear = nn.Linear(300, self.hgt_hidden_dim)
        self.disease_feature_linear = nn.Linear(64, self.hgt_hidden_dim)
        self.protein_feature_linear = nn.Linear(320, self.hgt_hidden_dim)

        self.hgt_blocks = nn.ModuleList(
            [
                ResidualHGTBlock(
                    hidden_dim=self.hgt_hidden_dim,
                    num_heads=args.hgt_head,
                    num_ntypes=3,
                    num_etypes=6,
                    dropout=args.dropout,
                )
                for _ in range(args.hgt_layer)
            ]
        )
        self.drug_hgt_proj = nn.Linear(self.hgt_hidden_dim, self.fusion_dim)
        self.disease_hgt_proj = nn.Linear(self.hgt_hidden_dim, self.fusion_dim)

        self.drug_fusion = GatedFusion(self.fusion_dim)
        self.disease_fusion = GatedFusion(self.fusion_dim)
        self.pair_head = PairScoringHead(self.fusion_dim, args.dropout)

    def _hetero_forward(self, hetero_graph, feature_dict):
        hetero_graph = hetero_graph.to(self.device)
        hetero_graph.ndata["h"] = {
            "drug": self.drug_feature_linear(feature_dict["drug"].to(self.device)),
            "disease": self.disease_feature_linear(feature_dict["disease"].to(self.device)),
            "protein": self.protein_feature_linear(feature_dict["protein"].to(self.device)),
        }

        homo_graph = dgl.to_homogeneous(hetero_graph, ndata="h")
        hidden = homo_graph.ndata["h"]
        for block in self.hgt_blocks:
            hidden = block(homo_graph, hidden)

        local_ids = homo_graph.ndata["_ID"].long()
        type_ids = homo_graph.ndata["_TYPE"].long()

        drug_embeddings = torch.zeros(
            self.args.drug_number,
            self.hgt_hidden_dim,
            device=self.device,
        )
        disease_embeddings = torch.zeros(
            self.args.disease_number,
            self.hgt_hidden_dim,
            device=self.device,
        )

        drug_type_id = hetero_graph.get_ntype_id("drug")
        disease_type_id = hetero_graph.get_ntype_id("disease")

        drug_mask = type_ids == drug_type_id
        disease_mask = type_ids == disease_type_id

        drug_embeddings[local_ids[drug_mask]] = hidden[drug_mask]
        disease_embeddings[local_ids[disease_mask]] = hidden[disease_mask]

        return self.drug_hgt_proj(drug_embeddings), self.disease_hgt_proj(disease_embeddings)

    def forward(self, drug_graph, disease_graph, hetero_graph, feature_dict, sample_index):
        drug_graph_embedding = self.drug_encoder(drug_graph)
        disease_graph_embedding = self.disease_encoder(disease_graph)

        drug_hgt_embedding, disease_hgt_embedding = self._hetero_forward(hetero_graph, feature_dict)

        fused_drug = self.drug_fusion(drug_graph_embedding, drug_hgt_embedding)
        fused_disease = self.disease_fusion(disease_graph_embedding, disease_hgt_embedding)

        logits = self.pair_head(fused_drug, fused_disease, sample_index)
        gate_penalty = self.drug_fusion.l1_penalty() + self.disease_fusion.l1_penalty()

        return logits, gate_penalty
