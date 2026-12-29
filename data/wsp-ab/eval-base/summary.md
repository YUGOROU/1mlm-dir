# Evaluation summary

- checkpoint: `data/wsp-ab/base/checkpoint.pt` (step 2000)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 64
- valid (parse) rate: 0.953
- realizable rate: 0.953
- constraint-clean rate: 0.938
- constraint violations: 1 total (0.016 per valid sample)
  - filler_allowed: 1
- distinct-1: 98/582 (0.168)
- distinct-2: 203/518 (0.392)

### Examples
- サラダを食べました。
- 今日学校でぜひ働いた。
- 山で働きます。
- ときどき登ります。
- 今晩歌った。

## Prefix continuation (train distribution)
- samples: 32
- clean rate: 0.969
- status counts: {'clean': 31, 'invalid': 1}

## Prefix continuation (held-out unseen compositions)
- samples: 32
- clean rate: 0.938
- status counts: {'constraint_violation': 1, 'clean': 30, 'invalid': 1}
  - filler_allowed: 1
- generalization gap (train - holdout clean rate): +0.031
