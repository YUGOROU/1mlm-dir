# Evaluation summary

- checkpoint: `data/phaseB-smoke/ckpt/checkpoint.pt` (step 500)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 128
- valid (parse) rate: 0.906
- realizable rate: 0.906
- constraint-clean rate: 0.695
- constraint violations: 32 total (0.276 per valid sample)
  - filler_allowed: 7
  - slot_allowed: 6
  - time_tense_coherence: 19
- distinct-1: 101/1236 (0.082)
- distinct-2: 249/1108 (0.225)

### Examples
- 来年ジムで散歩します。
- カフェで写真を撮りました。
- 音楽を聞きます。
- 先月レストランに帰った。
- 図書館で飲みませんでした。

## Prefix continuation
- samples: 64
- clean rate: 0.750
- status counts: {'clean': 48, 'constraint_violation': 10, 'invalid': 6}
  - filler_allowed: 2
  - slot_allowed: 5
  - time_tense_coherence: 3

## LLM-as-a-judge
- model: deepseek-v4-1-flash-1017 (temperature 0.0, reasoning_effort low)
- endpoint: https://api.mistral.ai/v1/chat/completions
- samples: 16, success rate: 0.938
  - attempt: deepseek-v4-1-flash-1017 (reasoning_effort=low): success 0.938
- mean naturalness: 3.27
- mean meaning_correspondence: 4.13
- mean domain_appropriateness: 3.40
