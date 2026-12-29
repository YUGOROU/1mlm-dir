# Evaluation summary

- checkpoint: `data/wsp-ab/wsp/checkpoint.pt` (step 2000)
- seed: 0, device: mps
- generation: temperature 1.0, max_new_tokens 40

## Unconditional generation
- samples: 64
- valid (parse) rate: 0.156
- realizable rate: 0.156
- constraint-clean rate: 0.156
- constraint violations: 0 total (0.000 per valid sample)
- distinct-1: 140/845 (0.166)
- distinct-2: 420/781 (0.538)

### Examples
- 歌った。
- 勉強する。
- 空港で見ない。
- ジムで先生と遊んだ。
- 飛行機は便利だった。

## Prefix continuation (train distribution)
- samples: 32
- clean rate: 0.406
- status counts: {'clean': 13, 'invalid': 18, 'no_end': 1}

## Prefix continuation (held-out unseen compositions)
- samples: 32
- clean rate: 0.406
- status counts: {'invalid': 17, 'clean': 13, 'no_end': 2}
- generalization gap (train - holdout clean rate): +0.000
