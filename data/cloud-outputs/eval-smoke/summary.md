# Evaluation summary

- checkpoint: `data/cloud-outputs/checkpoint-smoke.pt` (step 6511)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 64
- valid (parse) rate: 1.000
- realizable rate: 1.000
- constraint-clean rate: 1.000
- constraint violations: 0 total (0.000 per valid sample)
- distinct-1: 63/556 (0.113)
- distinct-2: 126/492 (0.256)

### Examples
- ジムで起きます。
- 来年ジムで読みます。
- 買いました。
- 今月寝ない。
- 買います。

## Prefix continuation (train distribution)
- samples: 32
- clean rate: 1.000
- status counts: {'clean': 32}

## Prefix continuation (held-out unseen compositions)
- samples: 32
- clean rate: 1.000
- status counts: {'clean': 32}
- generalization gap (train - holdout clean rate): +0.000
