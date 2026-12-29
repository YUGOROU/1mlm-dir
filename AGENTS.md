# AGENTS.md (project: 1m-lm)

## Communication style

- **Do NOT use phase alphabet names** (e.g. "Phase A/B/C/D/E", "Option A/B/D/E", "Track A/B") in conversation with the user.
  The user has explicitly requested that explanations and questions use concrete item names
  that both parties already understand, so the user does not need to search for references.
  Use descriptive names like "人工言語の探索", "多ターン会話対応", "入力時の矛盾拒否",
  "生成時の制約デコーディング" instead of alphabet labels.
- This applies to all phase/option/track naming from planning documents.

## Author metadata

- Project metadata author: `Yugo Ito <build@yugoito.dev>`
- Git commit identity: repo-global `YUGOROU <yugorourou@icloud.com>` (do not change)

## Key constraints

- Realizer/converter may use ONLY dictionary + explicit rules. No external knowledge.
- Encoder/parser must be exact inverses (verified by tests).
- 1M parameter budget includes WSP fixed weights. Vocab budget: 2,048 ceiling.
- Final proof required: the 1M model itself decides utterance content (frame-only prefix generation).
- Judge secrets: inject at runtime via `op run` with `op://<vault>/<item>`
  as `MISTRAL_API_KEY` (full reference path kept out of the public repo).
  Never read the value, never log plaintext.
- Generated datasets live in `data/` (gitignored via root-anchored `/data/`).
- User is JST (UTC+9). Report ETA in JST + predicted cost.
- Long jobs: local → background process; HF jobs → `hf jobs inspect` / `hf jobs wait`.
