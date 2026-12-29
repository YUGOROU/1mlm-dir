# Evaluation summary

- checkpoint: `data/scale-smoke/ckpt/checkpoint.pt` (step 652)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 64
- valid (parse) rate: 0.938
- realizable rate: 0.938
- constraint-clean rate: 0.875
- constraint violations: 4 total (0.067 per valid sample)
  - slot_allowed: 2
  - time_tense_coherence: 2
- distinct-1: 67/555 (0.121)
- distinct-2: 134/491 (0.273)

### Examples
- 来年ジムで音楽を聞きます。
- 今日遊びます。
- 音楽を聞きます。
- 先月レストランに帰った。
- 図書館で飲みませんでした。

## Prefix continuation (train distribution)
- samples: 32
- clean rate: 0.812
- status counts: {'constraint_violation': 4, 'clean': 26, 'invalid': 2}
  - filler_allowed: 1
  - slot_allowed: 2
  - time_tense_coherence: 2

## Prefix continuation (held-out unseen compositions)
- samples: 32
- clean rate: 0.875
- status counts: {'clean': 28, 'invalid': 3, 'constraint_violation': 1}
  - slot_allowed: 1
- generalization gap (train - holdout clean rate): -0.062
