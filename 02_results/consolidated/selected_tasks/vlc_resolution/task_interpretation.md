# VLC Resolution

- Task group: `main`
- Baseline best: `logistic_regression` with macro F1 0.8857
- DL core best: `cnnlstm` with macro F1 0.8604
- Better between baseline and DL: `baseline`
- Best full7 prefix: 3.0s with macro F1 0.9355
- Best attacker4 prefix: 1.0s with macro F1 0.9512
- attacker4 short-prefix view: 1s = 0.9512, 5s = 0.8523

## Interpretation
- Under attacker4, this task is strong at 5s.
- At 1s, attacker4 remains very strong.
- Privacy-claim support: `yes`. Accuracy cleared twice-random by 1.0s. Reached 90% of 5s macro F1 by 1.0s. Attacker4 is the cleaner privacy-adversary setting.
- The tabular baseline remained stronger than the raw-sequence DL core for this task.
- This task reflects a more realistic playback setting and remains informative beyond the tightly controlled FFmpeg-only scenarios.
