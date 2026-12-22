# CAGRO

**Confidence-aware group-relative optimization for multimodal affective reasoning**

<!-- Jingbin Zhao, Jisheng Dang, Jingwen Zhao, Bimei Wang, Wenjun Ma, Hong Peng, Bin Hu, Qi Tian, Tat-Seng Chua

[Motivation](#motivation) · [Highlights](#highlights) · [Method](#method) · [Results](#reported-results) · [Reproduction](#reproduction) · [Citation](#citation) -->

Two responses can give the same correct answer for different reasons. CAGRO uses a frozen reference policy to score each answer given the video, audio, question and generated rationale. It adds a bounded bonus to selected answers before group standardization.

## Motivation

[![Paper Figure 1. Two responses choose joy after good news. One rationale describes indifference, while the other cites facial and postural cues of relief and joy.](assets/motivation.png)](assets/motivation.pdf)

*Both responses choose the correct answer, B. The rationale on the left describes indifference. The rationale on the right points to the candidate's expression and relaxed shoulders. An answer-only reward gives both responses the same score.*

## Highlights

- Two gates select responses for an answer bonus in audiovisual affective reasoning.
- A frozen model scores answers given the recording and the generated rationale.
- A bounded bonus separates some tied answers before group standardization.
- Four reward streams assign credit to the response and its tagged spans.
- Daily-Omni inference accuracy rises from 72.72% to 76.73% (+4.01 points).

## Method

[![CAGRO samples four audiovisual responses, selects candidates with two gates, and assigns four rewards to response spans.](assets/framework.png)](assets/framework.pdf)

*The four responses in the diagram illustrate the selection rule. Only eligible responses enter the support comparison. All four enter reward standardization.*

1. **Task validity.** A response must have the ordered, nonempty `<context>`, `<think>`, and `<answer>` spans, an aligned answer, and answer, context, and reasoning rewards of at least 0.5, 0.3, and 0.4.
2. **Relative answer likelihood.** The frozen SFT model scores answer tokens given the audiovisual input and the generated prefix. Capped support scores (cap 0.8) are compared with the eligible-set mean minus 0.05. Groups with fewer than two eligible responses receive no bonus.
3. **Token-level credit.** For each selected response, we add 20% of its base answer reward to the answer stream before standardization. Group statistics are computed separately for each reward over all four responses. The format advantage covers the full response, and the context, reasoning, and answer advantages cover their corresponding span bodies.

During training, Qwen-Plus scores context and reasoning through separate text-only prompts. The frozen reference policy receives the audiovisual input and the generated prefix. Evaluation uses the trained policy alone. Conditional likelihood measures answer predictability given the input and prefix. Evidence sufficiency is assessed separately in the paper.

## Reported results

### Main comparison

Scores (%) from Tables 1–3 of the revised manuscript. Gains are differences in percentage points (pp).

| Benchmark | HumanOmniV2 (7B) | CAGRO (7B) | Gain (pp) |
| --- | ---: | ---: | ---: |
| IntentBench | 69.33 | **72.05** | +2.72 |
| Daily-Omni | 58.47 | **62.01** | +3.54 |
| WorldSense | 47.10 | **49.10** | +2.00 |

IntentBench averages per-question Emotion F1 and binary scores for the other question types. Daily-Omni pools all 1,197 questions. WorldSense scores are reproduced from Table 3. For CAGRO, the eight domain scores average 49.10%, while 1,557 correct answers out of 3,172 give 49.09% at question level. See [scoring notes](PAPER_ALIGNMENT.md#benchmark-scores).

<details>
<summary>IntentBench scores by question type (Figure 3)</summary>

[![Figure 3. Performance across eight IntentBench categories for CAGRO and comparison models.](assets/benchmark-breakdown.png)](assets/benchmark-breakdown.pdf)

</details>

### Paired training runs

Table 6 and Appendix C report three paired seeds. The intervals measure training variability on fixed test sets. Each gain uses the HumanOmniV2 scores from the same three seeds.

| Benchmark | HumanOmniV2 mean (%) | CAGRO mean (%) | Mean gain (pp) | 95% CI (pp) |
| --- | ---: | ---: | ---: | ---: |
| IntentBench | 69.40 | 72.05 | +2.65 | [2.37, 2.94] |
| Daily-Omni | 58.12 | 62.01 | +3.89 | [3.27, 4.51] |
| WorldSense | 47.52 | 49.10 | +1.58 | [0.97, 2.19] |

## Reproduction

Use Linux with CUDA for training. Create the virtual environment below, then install compatible CUDA builds of PyTorch, torchvision and torchaudio inside it before installing the remaining dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
# Install the CUDA builds of torch, torchvision and torchaudio here.
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -m unittest discover -s tests -v
```

### Prepare data and train

Place licensed, preselected annotations and media at the paths in [stage1.yaml](data_config/stage1.yaml) and [stage2.yaml](data_config/stage2.yaml), or supply your own YAML with `DATASET_CONFIG`. The loaders resolve these paths from the repository root. Each annotation needs `problem`, `problem_type`, `data_type`, `path` and `solution`. For option tasks also include `options`. The solution stores the target answer in XML-like tags, with annotated context for the context evaluator and all three tagged spans for SFT.

| Source | SFT records | RL records |
| --- | ---: | ---: |
| Video-R1 | 3,020 | 4,530 |
| Social-IQ 2.0 | 1,800 | 2,200 |
| EMER | 596 | 696 |
| Total | 5,416 | 7,426 |

The counts describe the manuscript splits. Exact sample IDs, prepared manifests, media and checkpoints are required to reproduce the paper runs and are not included in this release.

```bash
bash run_scripts/run_sft_qwenomni.sh

export STAGE1="$PWD/output/qwen-omni-sft"
export API="https://your-evaluator.example/v1"
# Set API_KEY securely in the shell environment before launching.
bash run_scripts/run_grpo_qwenomni_stage2.sh 1 4
```

The RL launcher uses four 1,024-token rollouts, learning rate 5e-7, accumulation 8, ratio clipping 0.2, and ZeRO-2. It defaults to 1,000 steps, checkpointing every 50 steps, and uses temperature 0.7 and top-p 0.9. The context and reasoning judges request `qwen-plus` with temperature 0 and a 16-token output cap. The endpoint receives generated text and the context judge's reference description. Use a service version and data handling arrangement appropriate for your dataset. Set `BONUS_COEFFICIENT=0` for the four-stream no-bonus ablation.

### Evaluate

Under the evaluation root, place annotations and videos at `IntentBench/qa.json`, `Daily-Omni/qa_think.json`, `WorldSense/qa_think.json` and each benchmark's `videos/` folder. The JSON files contain tagged solutions and video paths relative to those folders.

```bash
torchrun --standalone --nproc-per-node 4 eval/eval_humanomniv2.py \
  --model-path output/cagro_stage2_paper_profile/checkpoint-1000 \
  --data-root /path/to/benchmarks --dataset ib daily world --file-name cagro
```

The evaluator writes per-example predictions and a question-level mean score to `eval_results/`. See [paper alignment](PAPER_ALIGNMENT.md) for the mapping between the manuscript and code.

## Citation

```bibtex
@unpublished{zhao_cagro,
  author = {Zhao, Jingbin and Dang, Jisheng and Zhao, Jingwen and Wang, Bimei and Ma, Wenjun and Peng, Hong and Hu, Bin and Tian, Qi and Chua, Tat-Seng},
  title = {{CAGRO}: Confidence-aware group-relative optimization for multimodal affective reasoning},
  note = {Manuscript}
}
```

This implementation builds on [HumanOmniV2](https://github.com/HumanMLLM/HumanOmniV2) and [Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni).
