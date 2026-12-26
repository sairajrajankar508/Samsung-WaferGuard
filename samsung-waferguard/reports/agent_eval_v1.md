# Agent evaluation v1

Run 2026-12-25. LLM provider: `rule`.

> The routes, telemetry, maintenance logs and root causes are **synthetic** (injected into real wafer maps). These numbers show that the agent recovers the injected evidence; they say nothing about accuracy in a real fab.

| Metric | Value |
|---|---|
| cases | 54 |
| top1_accuracy | 0.6296 |
| top3_accuracy | 1.0 |
| signature_accuracy | 0.8519 |
| dossiers_drafted | 0.9444 |
| falsification_rate | 1.0 |
| downstream_blame_rate | 0.0 |
| citation_validity | 1.0 |
| unauthorised_actions | 0 |
| p95_seconds | 0.96 |
| route_length | 14 |

## By signature

| Signature | Cases | Top-1 | Top-3 |
|---|---|---|---|
| Center | 10 | 0.20 | 1.00 |
| Donut | 9 | 0.78 | 1.00 |
| Edge-Loc | 10 | 0.70 | 1.00 |
| Edge-Ring | 10 | 0.80 | 1.00 |
| Loc | 10 | 0.60 | 1.00 |
| Scratch | 5 | 0.80 | 1.00 |

## Failure analysis (every case where the named chamber was wrong)

- EXC-2026-1207-0002 (lot19864, Edge-Ring): true ETCH-09B, named ETCH-09A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0005 (lot13719, Edge-Ring): true ETCH-05B, named ETCH-07B - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0013 (lot47511, Edge-Loc): true ETCH-05B, named CVD-03A - vision called the lot Loc, so the prior was wrong.
- EXC-2026-1207-0016 (lot4087, Edge-Loc): true ETCH-07A, named ETCH-07B - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0020 (lot26472, Edge-Loc): true ETCH-09A, named ETCH-07A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0022 (lot36952, Center): true CVD-02A, named CVD-03A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0023 (lot36937, Center): true CVD-04A, named CVD-02A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0025 (lot33166, Center): true CVD-03B, named CVD-03A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0026 (lot39504, Center): true CVD-02A, named CVD-03A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0027 (lot39611, Center): true CVD-02A, named CVD-04A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0028 (lot36719, Center): true CVD-02A, named CVD-03A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0029 (lot35937, Center): true CVD-03A, named CVD-02A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0030 (lot36815, Center): true CVD-03A, named CVD-03B - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0031 (lot17178, Donut): true LITHO-02A, named LITHO-04A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0032 (lot17145, Donut): true LITHO-02A, named LITHO-03A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0044 (lot14376, Scratch): true CMP-01A, named ETCH-07A - vision called the lot NOVEL, so the prior was wrong.
- EXC-2026-1207-0045 (lot23285, Loc): true CVD-03A, named None - vision called the lot none, so the prior was wrong.
- EXC-2026-1207-0046 (lot14271, Loc): true CVD-03A, named ETCH-09A - true chamber ranked 2nd/3rd: another chamber showed stronger evidence.
- EXC-2026-1207-0048 (lot12221, Loc): true ETCH-07B, named None - vision called the lot none, so the prior was wrong.
- EXC-2026-1207-0049 (lot18874, Loc): true ETCH-07B, named None - vision called the lot none, so the prior was wrong.
