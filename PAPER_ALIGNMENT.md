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

## Benchmark scores

The main comparison uses the manuscript's reported totals. The paired analysis uses the three runs per model in Appendix C. The two tables use different HumanOmniV2 reference scores.

- **IntentBench.** The question counts for Why, How, What, When, Who/Which, Other, Emotion and Deception are 698, 632, 480, 14, 25, 507, 133 and 200. Weighting the displayed CAGRO scores by these counts gives 72.05%.
- **Daily-Omni.** The 30 s and 60 s subsets contain 647 and 550 questions. Their displayed CAGRO accuracies of 64.56% and 59.02% give a pooled 62.01%.
- **WorldSense.** The eight displayed CAGRO domain scores have an unweighted mean of 49.10%. The separate count of 1,557 correct answers out of 3,172 in Appendix A gives 49.09% at question level. The evaluation script computes the question-level mean. Keep the aggregation method and run identifier with each exported result.

For the paired analysis, subtract the HumanOmniV2 score from the CAGRO score for each matching seed. The 95% interval uses the mean paired difference plus or minus 4.30265 times its sample standard deviation divided by the square root of three.

## Scope of the release

The release contains the training and evaluation code. The manuscript's matched HumanOmniV2 runs, additional controls, exact evaluator snapshot and overlap audit require the original experiment records.
