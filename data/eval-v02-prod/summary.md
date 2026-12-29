# Evaluation summary

- checkpoint: `data/cloud-outputs/prod-v02/checkpoint.pt` (step 244141)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 128
- valid (parse) rate: 1.000
- realizable rate: 1.000
- constraint-clean rate: 1.000
- constraint violations: 0 total (0.000 per valid sample)
- distinct-1: 134/1209 (0.111)
- distinct-2: 329/1081 (0.304)

### Examples
- サラダを食べました。
- 今日学校でよく働いた。
- 店で働きます。
- ときどき登ります。
- 今晩歌った。

## Prefix continuation (train distribution)
- samples: 64
- clean rate: 1.000
- status counts: {'clean': 64}

## Prefix continuation (held-out unseen compositions)
- samples: 64
- clean rate: 0.984
- status counts: {'clean': 63, 'invalid': 1}
- generalization gap (train - holdout clean rate): +0.016

## LLM-as-a-judge
- model: deepseek-v4-1-flash-1017 (temperature 0.0, reasoning_effort low)
- endpoint: https://api.mistral.ai/v1/chat/completions
- samples: 16, success rate: 1.000
  - attempt: deepseek-v4-1-flash-1017 (reasoning_effort=low): success 1.000
- mean naturalness: 3.94
- mean meaning_correspondence: 4.88
- mean domain_appropriateness: 4.50
