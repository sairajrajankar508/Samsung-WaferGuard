# ADR 2: Synthetic fab context around real wafer maps

**Context.** WM-811K has no routing or sensor history and SECOM has no wafer maps.

**Decision.** Routes, maintenance logs and root causes are generated with a fixed seed. Telemetry
reuses SECOM noise and missingness, re-scaled to physical units, with drift injected around events.
Lots of an event are placed on the same chamber within +-1.5 h. Ground truth is stored apart and
read only by evaluation.

**Consequences.** Agent accuracy measures recovery of an injected signal, not real-fab accuracy.
Lot calendar times are not exactly in lot-ID order for event lots.
