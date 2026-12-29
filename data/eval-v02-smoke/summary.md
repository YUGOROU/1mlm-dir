# Evaluation summary

- checkpoint: `data/train-v02-smoke/checkpoint.pt` (step 4883)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 128
- valid (parse) rate: 0.984
- realizable rate: 0.984
- constraint-clean rate: 0.984
- constraint violations: 0 total (0.000 per valid sample)
- distinct-1: 142/1240 (0.115)
- distinct-2: 358/1112 (0.322)

### Examples
- サラダを食べました。
- 今日学校でワインを注文した。
- 店で働きます。
- まっすぐ登ります。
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
