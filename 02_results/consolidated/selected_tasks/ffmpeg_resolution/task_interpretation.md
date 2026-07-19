# FFmpeg Resolution

- Task group: `main`
- Baseline best: `xgboost` with macro F1 0.9967
- DL core best: `1dcnn` with macro F1 0.9869
- Better between baseline and DL: `baseline`
- Best full7 prefix: 5.0s with macro F1 0.9930
- Best attacker4 prefix: 5.0s with macro F1 0.9636
- attacker4 short-prefix view: 1s = 0.8568, 5s = 0.9636

## Interpretation
- Under attacker4, this task is very strong at 5s.
- At 1s, attacker4 remains strong.
- Privacy-claim support: `yes`. Accuracy cleared twice-random by 1.0s. Reached 90% of 5s macro F1 by 2.0s. Attacker4 is the cleaner privacy-adversary setting.
- The tabular baseline remained stronger than the raw-sequence DL core for this task.
- This is a tightly controlled FFmpeg attribute task, so strong inferability is especially relevant to the thesis privacy discussion.
