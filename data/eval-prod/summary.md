# Evaluation summary

- checkpoint: `data/cloud-outputs/prod/checkpoint.pt` (step 195313)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 64
- valid (parse) rate: 1.000
- realizable rate: 1.000
- constraint-clean rate: 1.000
- constraint violations: 0 total (0.000 per valid sample)
- distinct-1: 72/582 (0.124)
- distinct-2: 150/518 (0.290)

### Examples
- ジムで起きます。
- 来年ジムで音楽を聞きます。
- 今日遊びます。
- 音楽を聞きます。
- 先月レストランに帰った。

## Prefix continuation (train distribution)
- samples: 32
- clean rate: 1.000
- status counts: {'clean': 32}

## Prefix continuation (held-out unseen compositions)
- samples: 32
- clean rate: 1.000
- status counts: {'clean': 32}
- generalization gap (train - holdout clean rate): +0.000
