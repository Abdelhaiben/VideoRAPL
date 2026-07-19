# Task Definitions

| Task directory | Target | Scope | Evidence tier |
|---|---|---|---|
| `task_ffmpeg_decode_codec` | input codec | controlled decode | Strong |
| `task_ffmpeg_encode_codec` | output codec | controlled encode | Strong |
| `task_ffmpeg_resolution` | resolution | controlled FFmpeg | Strong |
| `task_ffmpeg_task_type` | decode/encode/transcode | controlled FFmpeg | Strong |
| `task_ffmpeg_transcode_target` | output codec | H.264 transcode | Strong |
| `task_vlc_resolution` | recorded resolution | VLC sessions | Bounded |
| `task_workload_all` | workload | controlled and manual | Bounded |
| `task_youtube_resolution` | requested/recorded resolution | YouTube sessions | Exploratory |
| `exploratory_video_vs_baseline` | video vs baseline | selected workloads | Demonstration-only |

YouTube labels must not be interpreted as independently verified delivered bitrate or resolution.
