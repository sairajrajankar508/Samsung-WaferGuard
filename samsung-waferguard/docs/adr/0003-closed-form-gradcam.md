# ADR 3: Closed-form Grad-CAM

**Context.** Single-wafer analysis must finish in under 30 ms on a CPU.

**Decision.** The classifier is one linear layer over globally pooled features of the last
residual block, so Grad-CAM weights equal `w_ck / 64`. No backward pass is run. A unit test
compares the result with autograd.

**Consequences.** Faster and simpler. If the classifier head gets hidden layers, this shortcut must
be replaced by `autograd_cam`.
