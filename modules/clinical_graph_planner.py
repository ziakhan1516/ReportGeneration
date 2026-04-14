import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.clinical_metrics import CLINICAL_LABEL_KEYS, CLINICAL_LABEL_SPECS


CLINICAL_GRAPH_EDGES = (
    ('her2', 'er'),
    ('her2', 'pr'),
    ('er', 'pr'),
    ('subtype', 'grade'),
    ('subtype', 'lymph_node'),
    ('grade', 'lymph_node'),
    ('grade', 'margin'),
    ('lymph_node', 'margin'),
)


class ClinicalEvidenceGraphPlanner(nn.Module):
    def __init__(self, d_model, dropout=0.1, graph_steps=2):
        super(ClinicalEvidenceGraphPlanner, self).__init__()
        self.node_keys = CLINICAL_LABEL_KEYS
        self.num_nodes = len(self.node_keys)
        self.d_model = d_model
        self.graph_steps = graph_steps

        self.node_queries = nn.Parameter(torch.randn(1, self.num_nodes, d_model))
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.graph_proj = nn.Linear(d_model, d_model)
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.classifiers = nn.ModuleDict({
            key: nn.Linear(d_model, len(CLINICAL_LABEL_SPECS[key]))
            for key in self.node_keys
        })
        self.value_embeddings = nn.ModuleDict({
            key: nn.Embedding(len(CLINICAL_LABEL_SPECS[key]), d_model)
            for key in self.node_keys
        })

        self.register_buffer('adjacency', self._build_adjacency())
        self.last_attention = None

    def forward(self, evidence_tokens, interventions=None):
        batch_size = evidence_tokens.size(0)
        node_state, attention = self._attend_to_evidence(evidence_tokens, batch_size)
        node_state = self._message_pass(node_state)

        logits = {}
        semantic_tokens = []
        for node_idx, key in enumerate(self.node_keys):
            task_logits = self.classifiers[key](node_state[:, node_idx])
            logits[key] = task_logits
            probs = F.softmax(task_logits, dim=-1)
            if interventions is not None and key in interventions:
                probs = self._intervene_probs(probs, interventions[key])
            task_token = torch.matmul(probs, self.value_embeddings[key].weight)
            semantic_tokens.append((task_token + node_state[:, node_idx]).unsqueeze(1))

        semantic_tokens = self.output_norm(torch.cat(semantic_tokens, dim=1))
        return {
            'tokens': semantic_tokens,
            'logits': logits,
            'attention': attention,
            'graph_consistency_loss': self._graph_consistency_loss(node_state)
        }

    def _attend_to_evidence(self, evidence_tokens, batch_size):
        queries = self.node_queries.expand(batch_size, -1, -1)
        query = self.query_proj(queries)
        key = self.key_proj(evidence_tokens)
        value = self.value_proj(evidence_tokens)

        scores = torch.matmul(query, key.transpose(1, 2)) / math.sqrt(self.d_model)
        attention = F.softmax(scores, dim=-1)
        self.last_attention = attention
        node_state = torch.matmul(self.dropout(attention), value)
        return node_state, attention

    def _message_pass(self, node_state):
        adjacency = self.adjacency.to(node_state.device)
        for _ in range(self.graph_steps):
            message = torch.einsum('ij,bjd->bid', adjacency, node_state)
            node_state = self.output_norm(node_state + self.dropout(self.graph_proj(message)))
        return node_state

    def _build_adjacency(self):
        adjacency = torch.eye(self.num_nodes)
        index = {key: idx for idx, key in enumerate(self.node_keys)}
        for src, dst in CLINICAL_GRAPH_EDGES:
            if src in index and dst in index:
                adjacency[index[src], index[dst]] = 1.0
                adjacency[index[dst], index[src]] = 1.0
        adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return adjacency

    def _graph_consistency_loss(self, node_state):
        adjacency = self.adjacency.to(node_state.device)
        edges = (adjacency > 0).float()
        edges.fill_diagonal_(0)
        if edges.sum() == 0:
            return node_state.new_tensor(0.0)
        node_basis = F.normalize(node_state, p=2, dim=-1)
        cosine = torch.matmul(node_basis, node_basis.transpose(1, 2))
        return ((1.0 - cosine) * edges.unsqueeze(0)).sum() / (edges.sum() * node_state.size(0))

    def _intervene_probs(self, probs, intervention_value):
        if isinstance(intervention_value, int):
            intervention_ids = probs.new_full((probs.size(0),), intervention_value, dtype=torch.long)
        elif torch.is_tensor(intervention_value):
            intervention_ids = intervention_value.to(probs.device).long()
        else:
            raise ValueError('Intervention values must be int or tensor label ids.')
        return F.one_hot(intervention_ids, num_classes=probs.size(-1)).type_as(probs)
