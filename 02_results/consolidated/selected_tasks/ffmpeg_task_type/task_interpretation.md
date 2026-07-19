# FFmpeg Task Type

- Task group: `main`
- Baseline best: `xgboost` with macro F1 0.9180
- DL core best: `cnnlstm` with macro F1 0.9000
- Better between baseline and DL: `baseline`
- Best full7 prefix: 5.0s with macro F1 0.8877
- Best attacker4 prefix: 5.0s with macro F1 0.8911
- attacker4 short-prefix view: 1s = 0.7253, 5s = 0.8911

## Interpretation
- Under attacker4, this task is strong at 5s.
- At 1s, attacker4 remains meaningful.
- Privacy-claim support: `yes`. Accuracy cleared twice-random by 1.0s. Reached 90% of 5s macro F1 by 3.0s. Attacker4 is the cleaner privacy-adversary setting.
- The tabular baseline remained stronger than the raw-sequence DL core for this task.
- This is a tightly controlled FFmpeg attribute task, so strong inferability is especially relevant to the thesis privacy discussion.
