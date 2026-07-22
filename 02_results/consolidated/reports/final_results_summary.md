# Final Results Summary

## Completed Phases
- Data collection, cleanup, audit, combination, final EDA, windowing, baseline ML, core DL, and live-prefix evaluation were completed before this consolidation script ran.
- This pack freezes the post-experiment summaries without retraining any model.

## Final Main Tasks
- Workload (`workload`)
- FFmpeg Task Type (`ffmpeg_task_type`)
- FFmpeg Decode Codec (`ffmpeg_decode_codec`)
- FFmpeg Resolution (`ffmpeg_resolution`)
- VLC Resolution (`vlc_resolution`)

## Baseline vs DL Core
- Baseline was stronger on: workload, ffmpeg_task_type, ffmpeg_resolution, vlc_resolution, ffmpeg_encode_codec, youtube_resolution
- DL core was stronger on: ffmpeg_decode_codec, ffmpeg_transcode_codec

## Privacy Interpretation
- attacker4 remained strong enough for the core privacy claim on: workload, ffmpeg_task_type, ffmpeg_decode_codec, ffmpeg_resolution, vlc_resolution, ffmpeg_encode_codec, ffmpeg_transcode_codec
- The strongest tasks overall under attacker4 were: video_vs_baseline, ffmpeg_transcode_codec, ffmpeg_decode_codec

## Task Scope
- Secondary tasks: ffmpeg_encode_codec, ffmpeg_transcode_codec
- Exploratory tasks: youtube_resolution, video_vs_baseline

## Publication-Ready Interpretation
- Controlled FFmpeg attributes are the clearest and most stable signal family in the final pack.
- VLC resolution remains meaningfully inferable outside the tightly controlled FFmpeg-only setting.
- Workload is harder because it spans many behaviors, but it still retains non-trivial inferability under short attacker4 prefixes.
- The attacker4 setting remains useful for privacy-risk discussion because several non-exploratory tasks remain inferable even under reduced channel access.
