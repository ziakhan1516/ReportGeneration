from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .att_model import pack_wrapper, AttModel
from .clinical_graph_planner import ClinicalEvidenceGraphPlanner
from .clinical_metrics import CLINICAL_LABEL_SPECS


def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

def pad_tokens(att_feats):
    # ---->pad
    H = att_feats.shape[1]
    _H, _W = int(np.ceil(np.sqrt(H))), int(np.ceil(np.sqrt(H)))
    add_length = _H * _W - H
    att_feats = torch.cat([att_feats, att_feats[:, :add_length, :]], dim=1)  # [B, N, L]
    return att_feats

def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


def subsequent_mask(size):
    attn_shape = (1, size, size)
    subsequent_mask = np.triu(np.ones(attn_shape), k=1).astype('uint8')
    return torch.from_numpy(subsequent_mask) == 0


class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed):
        super(Transformer, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed


    def forward(self, src, tgt, src_mask, tgt_mask):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, hidden_states, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), hidden_states, src_mask, tgt_mask)


    
class Encoder(nn.Module):
    def __init__(self, layer, N, PAM):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.d_model)
        self.PAM = clones(PAM, N)
        self.N = N
    def forward(self, x, mask):
        s=[]
        for i,layer in enumerate(self.layers):
            x = layer(x, mask)
            s.append(self.PAM[i](x))


        o = s[0]
        for i in range(1,len(s)):
            o +=  s[i]
        return o 
        
class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(d_model, dropout), 2)
        self.d_model = d_model

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class SublayerConnection(nn.Module):
    def __init__(self, d_model, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, hidden_states, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, hidden_states, src_mask, tgt_mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(d_model, dropout), 3)

    def forward(self, x, hidden_states, src_mask, tgt_mask):
        m = hidden_states
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)





class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = \
            [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
             for l, x in zip(self.linears, (query, key, value))]

        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class PAM(nn.Module):
    def __init__(self, dim=512):
        super(PAM, self).__init__()
        self.proj = nn.Conv2d(dim, dim, 13, 1, 13//2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 7, 1, 7//2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3//2, groups=dim)

    def forward(self, x):
        B, H, C = x.shape
        assert int(math.sqrt(H))**2==H, f'{x.shape}'
        cnn_feat = x.transpose(1, 2).view(B, C, int(math.sqrt(H)), int(math.sqrt(H))).contiguous()
        x = self.proj(cnn_feat)+cnn_feat+self.proj1(cnn_feat)+self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)

        return x


class EvidenceQueryBottleneck(nn.Module):
    def __init__(self, d_model, num_queries, num_heads, d_ff, dropout):
        super(EvidenceQueryBottleneck, self).__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_model))
        self.cross_attn = MultiHeadedAttention(num_heads, d_model, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sublayer = clones(SublayerConnection(d_model, dropout), 2)
        self.norm = LayerNorm(d_model)
        self.last_attention = None

    def forward(self, memory, memory_mask=None):
        batch_size = memory.size(0)
        queries = self.queries.expand(batch_size, -1, -1)
        queries = self.sublayer[0](queries, lambda x: self.cross_attn(x, memory, memory, memory_mask))
        self.last_attention = self.cross_attn.attn
        queries = self.sublayer[1](queries, self.feed_forward)
        return self.norm(queries)


class EncoderDecoder(AttModel):

    def make_model(self, tgt_vocab):
        c = copy.deepcopy
        attn = MultiHeadedAttention(self.num_heads, self.d_model)
        ff = PositionwiseFeedForward(self.d_model, self.d_ff, self.dropout)
        position = PositionalEncoding(self.d_model, self.dropout)
        pp = PAM(self.d_model)
        model = Transformer(
            Encoder(EncoderLayer(self.d_model, c(attn), c(ff), self.dropout), self.num_layers,pp),
            Decoder(
                DecoderLayer(self.d_model, c(attn), c(attn), c(ff), self.dropout),
                self.num_layers),
            lambda x: x,
            nn.Sequential(Embeddings(self.d_model, tgt_vocab), c(position))
            )
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        return model

    def __init__(self, args, tokenizer):
        super(EncoderDecoder, self).__init__(args, tokenizer)
        self.args = args
        self.num_layers = args.num_layers
        self.d_model = args.d_model
        self.d_ff = args.d_ff
        self.num_heads = args.num_heads
        self.dropout = args.dropout

   

        tgt_vocab = self.vocab_size + 1

        self.embeded = Embeddings(args.d_vf, tgt_vocab)
        self.model = self.make_model(tgt_vocab)
        self.logit = nn.Linear(args.d_model, tgt_vocab)
        self.logit_mesh = nn.Linear(args.d_model, args.d_model)
        self.use_evidence_bottleneck = getattr(args, 'use_evidence_bottleneck', False)
        self.evidence_return_patches = getattr(args, 'evidence_return_patches', True)
        self.evidence_diversity_weight = getattr(args, 'evidence_diversity_weight', 0.0)
        self.evidence_sparsity_weight = getattr(args, 'evidence_sparsity_weight', 0.0)
        self.evidence_counterfactual_weight = getattr(args, 'evidence_counterfactual_weight', 0.0)
        self.evidence_counterfactual_margin = getattr(args, 'evidence_counterfactual_margin', 0.0)
        self.use_semantic_planner = (
            self.use_evidence_bottleneck and getattr(args, 'use_semantic_planner', False)
        )
        self.semantic_planner_weight = getattr(args, 'semantic_planner_weight', 0.0)
        self.graph_consistency_weight = getattr(args, 'graph_consistency_weight', 0.0)
        self.evidence_aux_loss = None
        self.graph_consistency_loss = None
        self.ablate_evidence_during_sampling = False
        if self.use_evidence_bottleneck:
            self.evidence_bottleneck = EvidenceQueryBottleneck(
                args.d_model,
                args.num_evidence_tokens,
                args.num_heads,
                args.d_ff,
                args.dropout
            )
        if self.use_semantic_planner:
            self.clinical_graph_planner = ClinicalEvidenceGraphPlanner(
                args.d_model,
                args.dropout,
                getattr(args, 'clinical_graph_steps', 2)
            )
            self.semantic_logits = None
            self.semantic_graph_attention = None
        
    def init_hidden(self, bsz):
        return []

    def _prepare_feature(self, fc_feats, att_feats, att_masks, meshes= None):
        att_feats = pad_tokens(att_feats)
        att_feats, seq, _, att_masks, seq_mask, _= self._prepare_feature_forward(att_feats, att_masks, meshes)
        memory = self.model.encode(att_feats, att_masks)
        memory, att_masks = self._apply_evidence_bottleneck(memory, att_masks)
        if self.ablate_evidence_during_sampling and self.use_evidence_bottleneck:
            memory = self._ablate_evidence(memory)

        return fc_feats[..., :1], att_feats[..., :1], memory, att_masks

    def _prepare_feature_mesh(self, att_feats, att_masks=None, meshes=None):
        att_feats = pad_tokens(att_feats)
        att_feats, att_masks = self.clip_att(att_feats, att_masks)
        att_feats = pack_wrapper(self.att_embed, att_feats, att_masks)

        if att_masks is None:
            att_masks = att_feats.new_ones(att_feats.shape[:2], dtype=torch.long)
        att_masks = att_masks.unsqueeze(-2)

        if meshes is not None:
            # crop the last one
            meshes = meshes[:, :-1]
            meshes_mask = (meshes.data > 0)
            meshes_mask[:, 0] += True

            meshes_mask = meshes_mask.unsqueeze(-2)
            meshes_mask = meshes_mask & subsequent_mask(meshes.size(-1)).to(meshes_mask)
        else:
            meshes_mask = None

        return att_feats, meshes, att_masks, meshes_mask

    def _prepare_feature_forward(self, att_feats, att_masks=None, meshes=None, seq=None):

        att_feats, att_masks = self.clip_att(att_feats, att_masks)
        att_feats = pack_wrapper(self.att_embed, att_feats, att_masks)

        if att_masks is None:
            att_masks = att_feats.new_ones(att_feats.shape[:2], dtype=torch.long)
        att_masks = att_masks.unsqueeze(-2)

        if seq is not None:
            # crop the last one
            seq = seq[:, :-1]
            seq_mask = (seq.data > 0)
            seq_mask[:, 0] += True

            seq_mask = seq_mask.unsqueeze(-2)
            seq_mask = seq_mask & subsequent_mask(seq.size(-1)).to(seq_mask)
        else:
            seq_mask = None

        if meshes is not None:
            # crop the last one
            meshes = meshes[:, :-1]
            meshes_mask = (meshes.data > 0)
            meshes_mask[:, 0] += True

            meshes_mask = meshes_mask.unsqueeze(-2)
            meshes_mask = meshes_mask & subsequent_mask(meshes.size(-1)).to(meshes_mask)
        else:
            meshes_mask = None

        return att_feats, seq, meshes, att_masks, seq_mask, meshes_mask

    def _forward(self, fc_feats, att_feats,  report_ids, clinical_labels=None, att_masks=None):
        att_feats, report_ids, att_masks, report_mask = self._prepare_feature_mesh(att_feats, att_masks, report_ids)
        memory = self.model.encode(att_feats, att_masks)
        memory, att_masks = self._apply_evidence_bottleneck(memory, att_masks)
        out = self.model.decode(memory, att_masks, report_ids, report_mask)

        outputs = F.log_softmax(self.logit(out), dim=-1)

        if self.use_evidence_bottleneck:
            result = {'logprobs': outputs, 'aux_loss': self.evidence_aux_loss}
            if self.use_semantic_planner:
                result['semantic_logits'] = self.semantic_logits
                result['clinical_labels'] = clinical_labels
                result['semantic_weight'] = self.semantic_planner_weight
                result['graph_consistency_loss'] = self.graph_consistency_loss
                result['graph_consistency_weight'] = self.graph_consistency_weight
            if self.evidence_counterfactual_weight > 0:
                counterfactual_memory = self._ablate_evidence(memory.detach())
                counterfactual_out = self.model.decode(counterfactual_memory, att_masks, report_ids, report_mask)
                result['counterfactual_logprobs'] = F.log_softmax(self.logit(counterfactual_out), dim=-1)
                result['counterfactual_weight'] = self.evidence_counterfactual_weight
                result['counterfactual_margin'] = self.evidence_counterfactual_margin
            return result
        return outputs

    def core(self, it, fc_feats_ph, att_feats_ph, memory, state, mask):

        if len(state) == 0:
            ys = it.long().unsqueeze(1)
        else:
            ys = torch.cat([state[0][0], it.unsqueeze(1)], dim=1)
        out = self.model.decode(memory, mask, ys, subsequent_mask(ys.size(1)).to(memory.device))
        return out[:, -1], [ys.unsqueeze(0)]

    def _encode(self, fc_feats, att_feats, att_masks=None):

        att_feats, _, att_masks, _ = self._prepare_feature_mesh(att_feats, att_masks)
        out = self.model.encode(att_feats,att_masks)
        out, _ = self._apply_evidence_bottleneck(out, att_masks)
        return out

    def _sample_ablate(self, fc_feats, att_feats, meshes=None, att_masks=None):
        old_value = self.ablate_evidence_during_sampling
        self.ablate_evidence_during_sampling = True
        try:
            return self._sample(fc_feats, att_feats, meshes=meshes, att_masks=att_masks)
        finally:
            self.ablate_evidence_during_sampling = old_value

    def _apply_evidence_bottleneck(self, memory, memory_mask=None):
        if not self.use_evidence_bottleneck:
            return memory, memory_mask

        evidence_tokens = self.evidence_bottleneck(memory, memory_mask)
        self.evidence_aux_loss = self._evidence_regularization(evidence_tokens)
        semantic_tokens = None
        if self.use_semantic_planner:
            semantic_tokens = self._semantic_planner_tokens(evidence_tokens)
        evidence_mask = memory.new_ones(
            (memory.size(0), 1, evidence_tokens.size(1)),
            dtype=memory_mask.dtype if memory_mask is not None else torch.long
        )
        if memory_mask is None:
            memory_mask = memory.new_ones((memory.size(0), 1, memory.size(1)), dtype=evidence_mask.dtype)

        if semantic_tokens is not None:
            semantic_mask = memory.new_ones(
                (memory.size(0), 1, semantic_tokens.size(1)),
                dtype=memory_mask.dtype
            )
            evidence_tokens = torch.cat([semantic_tokens, evidence_tokens], dim=1)
            evidence_mask = torch.cat([semantic_mask, evidence_mask], dim=-1)

        if self.evidence_return_patches:
            return torch.cat([evidence_tokens, memory], dim=1), torch.cat([evidence_mask, memory_mask], dim=-1)
        return evidence_tokens, evidence_mask

    def _ablate_evidence(self, memory):
        num_queries = self.evidence_bottleneck.queries.size(1)
        if self.use_semantic_planner:
            num_queries += len(CLINICAL_LABEL_SPECS)
        counterfactual_memory = memory.clone()
        if self.evidence_return_patches and memory.size(1) > num_queries:
            patch_summary = memory[:, num_queries:, :].mean(dim=1, keepdim=True)
            counterfactual_memory[:, :num_queries, :] = patch_summary
        else:
            counterfactual_memory.zero_()
        return counterfactual_memory

    def _semantic_planner_tokens(self, evidence_tokens):
        planner_output = self.clinical_graph_planner(evidence_tokens)
        self.semantic_logits = planner_output['logits']
        self.semantic_graph_attention = planner_output['attention']
        self.graph_consistency_loss = planner_output['graph_consistency_loss']
        return planner_output['tokens']

    def _evidence_regularization(self, evidence_tokens):
        aux_loss = evidence_tokens.new_tensor(0.0)
        num_queries = evidence_tokens.size(1)
        if num_queries <= 1:
            return aux_loss

        eye = torch.eye(num_queries, device=evidence_tokens.device).unsqueeze(0)

        if self.evidence_diversity_weight > 0:
            token_basis = F.normalize(evidence_tokens, p=2, dim=-1)
            token_gram = torch.matmul(token_basis, token_basis.transpose(1, 2))
            token_loss = ((token_gram - eye) ** 2).sum(dim=(1, 2)) / (num_queries * (num_queries - 1))
            aux_loss = aux_loss + self.evidence_diversity_weight * token_loss.mean()

            attention = self.evidence_bottleneck.last_attention
            if attention is not None:
                attention = attention.mean(dim=1)
                attention_basis = F.normalize(attention, p=2, dim=-1)
                attention_gram = torch.matmul(attention_basis, attention_basis.transpose(1, 2))
                attention_loss = ((attention_gram - eye) ** 2).sum(dim=(1, 2)) / (num_queries * (num_queries - 1))
                aux_loss = aux_loss + self.evidence_diversity_weight * attention_loss.mean()

        if (self.evidence_sparsity_weight > 0 and
                self.evidence_bottleneck.last_attention is not None and
                self.evidence_bottleneck.last_attention.size(-1) > 1):
            attention = self.evidence_bottleneck.last_attention.mean(dim=1).clamp_min(1e-8)
            entropy = -(attention * attention.log()).sum(dim=-1)
            entropy = entropy / math.log(attention.size(-1))
            aux_loss = aux_loss + self.evidence_sparsity_weight * entropy.mean()

        return aux_loss
