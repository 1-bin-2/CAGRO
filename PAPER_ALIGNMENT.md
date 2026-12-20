# Paper alignment

This release builds on the [archived implementation](https://github.com/1-bin-2/CAGRO/tree/229b40eac84379b18057271f751ab0fa75216994) cited in the revision. File locations below follow the default training and evaluation entry points.

| Manuscript requirement | Implementation |
| --- | --- |
| Ordered, nonempty context, reasoning and answer spans | Strict parser in `src/open_r1/cagro.py` and format reward in `qwenomni_module.py` |
| Frozen SFT reference scores the answer body under the full audiovisual and generated prefix | Teacher-forced log probabilities and semantic masks in `trainer/grpo_trainer.py` |
| Task thresholds 0.5, 0.3 and 0.4, with valid formatting and answer alignment | `compute_cagro_gate` in `cagro.py` |
| Cap 0.8, compare only task-valid finite supports, require two eligible responses, use mean minus 0.05 | `compute_cagro_gate` |
| Add 0.2 times the base answer reward to the answer stream | Gate output and reward assembly in the trainer |
| Four independently standardized streams using population SD plus 1e-4 | `compute_advantage` in the trainer |
| Weights applied after standardization, with format broadcast and body-only semantic routing | Reward assembly and `compute_loss` |
| Clipped objective with rollout policy denominator, mean over tokens then responses | Rollout policy log probabilities stored before updates and used by `compute_loss` |
| Qwen-Plus text scoring, temperature 0, maximum 16 tokens | `gpt_api` in `vlm_modules/qwenomni_module.py` |
| Question-level averages and EMER label-set F1 | `eval/eval_humanomniv2.py` |

Gate metrics include activation and partial selection as separate group rates. Partial selection is logged over all groups. The reference is used only during training. The code reports raw and capped support separately when scoring rollouts.

The revised launcher uses the manuscript's 1,000-step released default. Attention defaults to SDPA so FlashAttention is optional. The SFT schedule keeps the archived launcher defaults. The paper-profile data configurations expect already selected manifests and do not infer the manuscript's sample IDs from larger source pools.

The matched HumanOmniV2 run, additional ablation protocols, exact evaluator service snapshot, source video overlap audit, and reconciled comparison scores require the corresponding experimental records. The code and site do not claim a new measurement or medical benchmark validation.
