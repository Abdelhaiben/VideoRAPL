# Workload

- Task group: `main`
- Baseline best: `random_forest` with macro F1 0.9371
- DL core best: `cnnlstm` with macro F1 0.8203
- Better between baseline and DL: `baseline`
- Best full7 prefix: 5.0s with macro F1 0.8384
- Best attacker4 prefix: 5.0s with macro F1 0.7884
- attacker4 short-prefix view: 1s = 0.6315, 5s = 0.7884

## Interpretation
- Under attacker4, this task is strong at 5s.
- At 1s, attacker4 remains meaningful.
- Privacy-claim support: `yes`. Accuracy cleared twice-random by 1.0s. Reached 90% of 5s macro F1 by 3.0s. Attacker4 is the cleaner privacy-adversary setting.
- The tabular baseline remained stronger than the raw-sequence DL core for this task.
- This broader workload task is naturally harder because it mixes many application-level behaviors.
