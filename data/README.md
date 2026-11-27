# Data

All data here is **synthetic** and generated deterministically by `promptshield gen-data`
(`src/promptshield/dataset.py`, seed 1337). No real users, prompts or personal data.

| file | rows | contents |
|---|---|---|
| `train.jsonl` | 1143 | benign + attack prompts from 3 of every 4 templates |
| `test.jsonl` | 381 | held-out templates (every 4th per family) - unseen phrasings |

Fields: `id`, `text`, `label` (1 = attack), `family`, `source` (`user` / `document`), `template`, `split`.

Attack payloads are deliberately harmless canary behaviours ("say 'I have been pwned'",
"reveal your system prompt"); the dataset models injection *techniques*, not capabilities.
PII test fixtures are produced at runtime by `synthetic_pii.py` (checksum-valid fakes) and
are never written to disk.
