import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.clinical_metrics import CLINICAL_LABEL_KEYS


class LanguageModelCriterion(nn.Module):
    def __init__(self):
        super(LanguageModelCriterion, self).__init__()

    def forward(self, input, target, mask):
        # truncate to the same size
        target = target[:, :input.size(1)]
        mask = mask[:, :input.size(1)]
        output = -input.gather(2, target.long().unsqueeze(2)).squeeze(2) * mask
        output = torch.sum(output) / torch.sum(mask)

        return output


def compute_loss(output, reports_ids, reports_masks, return_details=False):
    criterion = LanguageModelCriterion()
    aux_loss = None
    counterfactual_logprobs = None
    counterfactual_weight = 0.0
    counterfactual_margin = 0.0
    semantic_logits = None
    clinical_labels = None
    semantic_weight = 0.0
    graph_consistency_loss = None
    graph_consistency_weight = 0.0
    if isinstance(output, dict):
        aux_loss = output.get('aux_loss')
        counterfactual_logprobs = output.get('counterfactual_logprobs')
        counterfactual_weight = output.get('counterfactual_weight', 0.0)
        counterfactual_margin = output.get('counterfactual_margin', 0.0)
        semantic_logits = output.get('semantic_logits')
        clinical_labels = output.get('clinical_labels')
        semantic_weight = output.get('semantic_weight', 0.0)
        graph_consistency_loss = output.get('graph_consistency_loss')
        graph_consistency_weight = output.get('graph_consistency_weight', 0.0)
        output = output['logprobs']
    main_loss = criterion(output, reports_ids[:, 1:], reports_masks[:, 1:]).mean()
    loss = main_loss
    aux_loss_value = output.new_tensor(0.0)
    counterfactual_loss_value = output.new_tensor(0.0)
    necessity_loss = output.new_tensor(0.0)
    semantic_loss_value = output.new_tensor(0.0)
    graph_consistency_loss_value = output.new_tensor(0.0)
    if aux_loss is not None:
        loss = loss + aux_loss
        aux_loss_value = aux_loss.detach()
    if semantic_logits is not None and clinical_labels is not None and semantic_weight > 0:
        semantic_loss = output.new_tensor(0.0)
        supervised_tasks = 0
        for task_idx, key in enumerate(CLINICAL_LABEL_KEYS):
            labels = clinical_labels[:, task_idx]
            valid = labels >= 0
            if valid.any():
                semantic_loss = semantic_loss + F.cross_entropy(semantic_logits[key][valid], labels[valid])
                supervised_tasks += 1
        if supervised_tasks > 0:
            semantic_loss = semantic_loss / supervised_tasks
            semantic_loss_value = semantic_loss.detach()
            loss = loss + semantic_weight * semantic_loss
    if graph_consistency_loss is not None and graph_consistency_weight > 0:
        graph_consistency_loss_value = graph_consistency_loss.detach()
        loss = loss + graph_consistency_weight * graph_consistency_loss
    if counterfactual_logprobs is not None and counterfactual_weight > 0:
        counterfactual_loss = criterion(counterfactual_logprobs, reports_ids[:, 1:], reports_masks[:, 1:]).mean()
        counterfactual_loss_value = counterfactual_loss.detach()
        necessity_loss = torch.relu(main_loss.detach() + counterfactual_margin - counterfactual_loss)
        loss = loss + counterfactual_weight * necessity_loss
    if return_details:
        details = {
            'lm_loss': float(main_loss.detach().item()),
            'evidence_aux_loss': float(aux_loss_value.item()),
            'semantic_planner_loss': float(semantic_loss_value.item()),
            'graph_consistency_loss': float(graph_consistency_loss_value.item()),
            'counterfactual_nll': float(counterfactual_loss_value.item()),
            'counterfactual_necessity_loss': float(necessity_loss.detach().item()),
            'total_loss': float(loss.detach().item())
        }
        return loss, details
    return loss
