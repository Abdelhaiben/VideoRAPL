# Core Findings

- Controlled FFmpeg attributes are highly inferable in the final pack, especially ffmpeg_decode_codec, ffmpeg_resolution, ffmpeg_task_type.
- VLC resolution remains meaningfully inferable, with attacker4 5s macro F1 at 0.8523.
- Workload is moderately inferable rather than trivial, with attacker4 5s macro F1 at 0.7884.
- attacker4 often remains strong enough to support the privacy-risk discussion even after reducing the feature set from full7 to the four power channels.
- Binary video-vs-baseline is very easy in this dataset (best attacker4 macro F1 1.0000), but it should be treated as a coarse detector rather than a nuanced content classifier.
- YouTube resolution is exploratory only and should be interpreted cautiously because the data volume is limited, even though the best attacker4 macro F1 reached 0.7730.
