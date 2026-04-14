# Methodology Extension: Counterfactual Clinical Evidence Graph Planner MI-Gen

This repository now includes an optional research variant named Counterfactual Clinical Evidence Graph Planner MI-Gen.
It keeps the original WsiCaption baseline reproducible, while adding clinically structured graph evidence planning with diversity, weak semantic supervision, and counterfactual necessity regularization.

Blunt assessment: a plain query bottleneck is not enough for a NeurIPS-level claim. Query tokens already appear in BLIP-2-style vision-language models and in WSI captioning/classification systems such as PathM3. The defensible contribution here is not "we added queries"; it is that the learned WSI evidence is forced into a clinically structured graph plan and must be spatially non-redundant and counterfactually necessary for the generated report.

## Motivation

The original MI-Gen model treats the whole slide image as a long sequence of patch embeddings and improves spatial awareness with the hierarchical Position-Aware Module (PAM). This is a strong baseline, but the decoder still receives a large, redundant visual memory. Recent slide-level pathology VLM work suggests that report supervision is better used when the model learns compact slide-level evidence representations rather than relying only on dense patch streams.

The first bottleneck implementation in this fork used learned diagnostic evidence tokens after the PAM-enhanced encoder. That is a useful engineering step, but it is not sufficiently novel on its own. The strengthened method makes the WSI-specific contribution clearer: evidence queries must not collapse to the same regions or latent semantics, report-derived clinical semantics must be predictable from the evidence, and report likelihood should deteriorate when these evidence tokens are ablated.

## Novelty

Counterfactual Clinical Evidence Graph Planner MI-Gen adds a report-facing graph planner between WSI encoding and language decoding:

1. PAM still injects multi-scale spatial context into the patch sequence.
2. A small bank of learned evidence queries attends over the encoded WSI tokens.
3. Evidence-token embedding diversity discourages redundant clinical factors in the latent evidence set.
4. Evidence-attention-map diversity discourages all evidence tokens from attending to the same WSI regions.
5. A weakly supervised clinical graph planner predicts report-derived HER2, subtype, ER/PR, grade, lymph-node, and margin labels from the evidence tokens.
6. Clinical graph nodes exchange messages through a fixed pathology relation graph covering biomarker, subtype-grade, lymph-node, and margin dependencies.
7. Soft semantic graph tokens are inserted before decoding, so the report decoder sees explicit clinical planning tokens, not only uninterpreted visual memory.
8. Counterfactual evidence ablation replaces/removes the planner and evidence tokens and penalizes the model unless the report negative log-likelihood increases by a margin.
9. The decoder can attend to the planner/evidence tokens plus the dense patch memory, or to planner/evidence tokens only for a stricter bottleneck ablation.

This is intended to test whether report generation benefits from explicit clinical evidence planning, not merely more spatial convolution. It is related to query-based vision-language alignment, but the integration point is WSI-specific: the planner operates after spatially contextualized multiple-instance encoding, is weakly supervised from the report text itself, is regularized to cover non-redundant slide evidence, and is trained to be necessary for the report.

## Defendable Contributions

1. A WSI-specific clinical evidence graph planner inserted after PAM-enhanced multiple-instance encoding, rather than before spatial contextualization.
2. Weak semantic planner supervision extracted from the target report text itself, avoiding extra ROI masks, external retrieval databases, or manual clinical labels.
3. Soft clinical graph tokens for HER2, subtype, ER/PR, grade, lymph-node, and margin concepts are fed to the decoder as an interpretable intermediate plan.
4. Clinical graph message passing captures weak biomarker and morphology dependencies instead of treating clinical findings as independent classification heads.
5. Diversity regularization over both evidence embeddings and evidence-to-patch attention maps, addressing evidence-token collapse and dense WSI redundancy.
6. A counterfactual necessity objective: when planner/evidence tokens are ablated, the report likelihood should worsen by a margin. This attacks the main weakness of dense WSI report generators: the decoder can otherwise ignore the claimed evidence pathway.
7. A strict bottleneck ablation that separates "better generation from compact clinical evidence" from "better generation from simply giving the decoder more patch tokens."
8. The evidence attention maps and graph planner predictions can be inspected for clinical review, while report metrics and semantic extraction tasks remain directly comparable to WsiCaption.

## Implemented Evaluation

The code now adds clinical report metrics in `modules/clinical_metrics.py` and appends them to the existing BLEU/METEOR/ROUGE scores:

1. Clinical entity precision, recall, and F1 over rule-extracted pathology entities.
2. Clinical contradiction rate for matched entity keys with different values.
3. HER2 accuracy and macro F1 when HER2 is extractable from the reference report.
4. BRCA subtype accuracy and macro F1 when subtype is extractable from the reference report.
5. Evidence ablation metrics comparing normal generated reports with evidence-ablated generated reports.
6. Teacher-forced evidence NLL sensitivity: normal NLL, counterfactual NLL, and counterfactual NLL delta.

These are rule-based metrics. They are deliberately conservative and should be audited on your report format before final submission. If the report wording differs from the patterns, extend the regex rules rather than pretending the metric is complete.

## Literature Basis

- WsiCaption introduced PathText and MI-Gen for WSI-level report generation: https://papers.miccai.org/miccai-2024/paper/0761_paper.pdf
- TransMIL, NeurIPS 2021, showed that WSI instance correlations and spatial information matter for MIL: https://proceedings.neurips.cc/paper/2021/hash/10c272d06794d3e5785d5e7c5356e9ff-Abstract.html
- CONCH, Nature Medicine 2024, showed the value of image-caption pretraining for computational pathology: https://www.nature.com/articles/s41591-024-02856-4
- Prov-GigaPath, Nature 2024, showed that whole-slide modelling and ultra-large-context slide representation matter at scale: https://www.nature.com/articles/s41586-024-07441-w
- Virchow, Nature Medicine 2024, showed that large pathology foundation models can drive clinical-grade pan-cancer and biomarker tasks: https://www.nature.com/articles/s41591-024-03141-0
- BLIP-2 used a lightweight Querying Transformer to bridge visual encoders and language models: https://arxiv.org/abs/2301.12597
- PathM3 adapted query-based transformers for WSI classification and captioning, so a plain query bottleneck is not enough novelty: https://arxiv.org/abs/2403.08967
- PRISM highlighted slide-level report-supervised representations and report generation from tile embeddings: https://arxiv.org/abs/2405.10254
- PathAlign further supports report-supervised WSI vision-language alignment at scale: https://openreview.net/forum?id=Q2nSLk9hKT
- Hu et al. 2025 showed that WSI report generation benefits from feature selection and knowledge retrieval, making evidence selection a timely direction: https://doi.org/10.1016/j.cmpb.2025.108677

## How To Run

Original MI-Gen remains the default:

```bash
python main.py --mode Train --image_dir <SLIDE_FEATURE_PATH> --ann_path <CAPTION_PATH> --split_path <SPLITS>
```

Enable Counterfactual Clinical Evidence Graph Planner MI-Gen:

```bash
python main.py --mode Train --use_evidence_bottleneck True --use_semantic_planner True --semantic_planner_weight 0.1 --clinical_graph_steps 2 --graph_consistency_weight 0.01 --num_evidence_tokens 64 --evidence_diversity_weight 0.01 --evidence_counterfactual_weight 0.05 --evidence_counterfactual_margin 0.2 --image_dir <SLIDE_FEATURE_PATH> --ann_path <CAPTION_PATH> --split_path <SPLITS>
```

Strict bottleneck ablation, where the decoder attends only to evidence tokens:

```bash
python main.py --mode Train --use_evidence_bottleneck True --use_semantic_planner True --semantic_planner_weight 0.1 --clinical_graph_steps 2 --graph_consistency_weight 0.01 --evidence_return_patches False --num_evidence_tokens 64 --evidence_diversity_weight 0.01 --evidence_counterfactual_weight 0.05 --evidence_counterfactual_margin 0.2 --image_dir <SLIDE_FEATURE_PATH> --ann_path <CAPTION_PATH> --split_path <SPLITS>
```

Suggested ablations:

- Original MI-Gen, no evidence bottleneck.
- Evidence bottleneck with 16, 32, 64, and 128 tokens.
- Evidence plus dense patch memory versus evidence-only memory.
- Semantic planner on versus off.
- Semantic planner weight 0.01, 0.05, 0.1, and 0.2.
- Clinical graph steps 0, 1, 2, and 3.
- Graph consistency weight 0, 0.001, 0.01, and 0.05.
- Diversity weight 0, 0.001, 0.01, and 0.05.
- Counterfactual weight 0, 0.01, 0.05, and 0.1.
- Optional attention entropy sparsity using `--evidence_sparsity_weight`, reported separately because over-sparsifying can hurt diffuse findings.
- Report metrics plus clinical semantic extraction for HER2 and subtype labels.

## Training Readiness

Before training starts, `main.py` now runs a sanity check on train, validation, and test splits:

1. sample counts for each split;
2. report word-length min/mean/max;
3. token-mask length min/mean/max;
4. first WSI feature tensor shape;
5. feature dimension consistency against `--d_vf`.

The tokenizer now uses `--ann_path` instead of a hardcoded local path, and the dataset now masks padded report tokens correctly. These two fixes are necessary for a valid training run.

## NeurIPS Reality Check

This is not NeurIPS-ready until the evidence claim is experimentally proven. Required experiments:

1. Compare against WsiCaption, vanilla Transformer, Mem-Transformer, PathM3-style query bottleneck, and a non-counterfactual evidence bottleneck.
2. Evaluate not only BLEU/ROUGE/METEOR, but also factual/clinical entity consistency, subtype/HER2 semantic extraction, and evidence ablation sensitivity.
3. Show evidence-token attention maps and quantify diversity. Pretty heatmaps alone are not evidence.
4. Run at least one cross-disease or out-of-distribution experiment. A single TCGA-BRCA split is not a NeurIPS argument.
5. Report computational cost and memory. If the method is too slow for WSI-length sequences, reviewers will attack it.
