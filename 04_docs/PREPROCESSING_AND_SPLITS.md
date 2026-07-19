# Preprocessing and Splits

Privacy processing removes exact wall-clock timestamps and timestamp-bearing run identifiers, rebases time to `elapsed_time_s`, and assigns deterministic public trace IDs. Energy, power, system telemetry, labels, phases, status, and termination flags are preserved.

Model windows contain 50 active-phase samples with a 25-sample stride and never cross trace boundaries. Of 589 traces, 580 produce 40,163 windows and nine are valid but too short. The controlled/manual window counts are 27,268 and 12,895. Classical windows contain 83 engineered features; deep models consume `(50, 7)` sequences.

Splits are trace-level 70/15/15 assignments produced with random state 42. Files, not windows, are assigned before window selection. Rare classes with fewer than three traces remain training-only; `vpn_on` has two training traces. Eight canonical task directories are provided, with the binary video-versus-baseline assignment explicitly separated as exploratory.

## Batch metadata

Private collection dates are converted into six controlled and seven manual anonymous batch IDs. Within-batch order is published only at trace grain. Canonical splits are trace-disjoint but may share anonymous batches across train, validation, and test; this is recorded in each split summary and must not be described as batch-held-out validation.
