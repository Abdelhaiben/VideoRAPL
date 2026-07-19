# Data Dictionary

## Dataset grains and public identifiers

One raw CSV represents one collection trace sampled at approximately 10 Hz. The filename is its stable `trace_id`. One processed window contains 50 active-phase samples from one trace; `window_dataset_index` aligns `window_manifest.csv`, `window_features.csv`, and axis zero of `window_sequences.npz`.

Exact wall-clock timestamps and private run identifiers are absent. `elapsed_time_s` is relative to the start of a trace. Anonymous `collection_batch_id` and `run_order_in_batch` occur only in trace-level metadata; they expose grouping and order without collection dates or times.

## Public raw trace schema

| Column | Type | Unit | Description |
| --- | --- | --- | --- |
| elapsed_time_s | numeric | s | Relative seconds since sampler start. |
| sample_index | numeric | — | Zero-based sample counter. |
| workload | text_or_boolean | — | Recorded workload label. |
| source_id | text_or_boolean | — | Recorded source/workload asset identifier. |
| source_dataset | text_or_boolean | — | Recorded source collection label. |
| phase | text_or_boolean | — | Collection phase: warmup, active, or cooldown. |
| app_name | text_or_boolean | — | Recorded application label. |
| task_type | text_or_boolean | — | Recorded task-type label. |
| is_video_workload | text_or_boolean | — | Recorded Boolean video-workload flag. |
| input_codec | text_or_boolean | — | Input codec label where applicable. |
| output_codec | text_or_boolean | — | Output codec label where applicable. |
| resolution | text_or_boolean | — | Undifferentiated recorded resolution label. |
| output_mode | text_or_boolean | — | Recorded output mode. |
| ffmpeg_stream_loop | numeric | — | Configured FFmpeg stream-loop count where applicable. |
| run_limit_mode | text_or_boolean | — | Recorded runtime limiting mode. |
| terminated_early | text_or_boolean | — | Whether the run reached a configured early wall-time termination. |
| energy_pkg_J | numeric | J | Recorded energy pkg J measurement. |
| energy_core_J | numeric | J | Recorded energy core J measurement. |
| energy_uncore_J | numeric | J | Recorded energy uncore J measurement. |
| energy_dram_J | numeric | J | Recorded energy dram J measurement. |
| delta_energy_pkg_J | numeric | J | Recorded delta energy pkg J measurement. |
| delta_energy_core_J | numeric | J | Recorded delta energy core J measurement. |
| delta_energy_uncore_J | numeric | J | Recorded delta energy uncore J measurement. |
| delta_energy_dram_J | numeric | J | Recorded delta energy dram J measurement. |
| power_pkg_W | numeric | W | Recorded power pkg W measurement. |
| power_core_W | numeric | W | Recorded power core W measurement. |
| power_uncore_W | numeric | W | Recorded power uncore W measurement. |
| power_dram_W | numeric | W | Recorded power dram W measurement. |
| cpu_util_pct | numeric | % | Recorded cpu util pct value. |
| cpu_freq_MHz | numeric | MHz | Recorded cpu freq MHz value. |
| cpu_temp_C | numeric | degC | Recorded cpu temp C value. |
| mem_percent | numeric | % | Recorded mem percent value. |
| status | text_or_boolean | — | Final recorded run status copied to sample rows. |

The first sample normally has missing delta-energy and power values because no preceding counter sample exists. `output_mode=null` denotes the FFmpeg null-output sink and is not missing data.

## Source-to-public privacy transformation

| Source field | Public field | Action | Privacy rationale |
| --- | --- | --- | --- |
| timestamp_iso | not distributed | removed | Exact wall-clock time is not required scientifically for this release. |
| elapsed_s | elapsed_time_s | renamed_and_rebased | Preserves relative timing while starting each public trace at zero. |
| sample_index | sample_index | retained | Scientifically relevant measurement, label, phase, or status field. |
| run_id | not distributed | removed | Contains exact collection time and original naming. |
| workload | workload | retained | Scientifically relevant measurement, label, phase, or status field. |
| source_id | source_id | retained | Scientifically relevant measurement, label, phase, or status field. |
| source_dataset | source_dataset | retained | Scientifically relevant measurement, label, phase, or status field. |
| phase | phase | retained | Scientifically relevant measurement, label, phase, or status field. |
| app_name | app_name | retained | Scientifically relevant measurement, label, phase, or status field. |
| task_type | task_type | retained | Scientifically relevant measurement, label, phase, or status field. |
| is_video_workload | is_video_workload | retained | Scientifically relevant measurement, label, phase, or status field. |
| input_codec | input_codec | retained | Scientifically relevant measurement, label, phase, or status field. |
| output_codec | output_codec | retained | Scientifically relevant measurement, label, phase, or status field. |
| resolution | resolution | retained | Scientifically relevant measurement, label, phase, or status field. |
| output_mode | output_mode | retained | Scientifically relevant measurement, label, phase, or status field. |
| ffmpeg_stream_loop | ffmpeg_stream_loop | retained | Scientifically relevant measurement, label, phase, or status field. |
| run_limit_mode | run_limit_mode | retained | Scientifically relevant measurement, label, phase, or status field. |
| terminated_early | terminated_early | retained | Scientifically relevant measurement, label, phase, or status field. |
| energy_pkg_J | energy_pkg_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| energy_core_J | energy_core_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| energy_uncore_J | energy_uncore_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| energy_dram_J | energy_dram_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| delta_energy_pkg_J | delta_energy_pkg_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| delta_energy_core_J | delta_energy_core_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| delta_energy_uncore_J | delta_energy_uncore_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| delta_energy_dram_J | delta_energy_dram_J | retained | Scientifically relevant measurement, label, phase, or status field. |
| power_pkg_W | power_pkg_W | retained | Scientifically relevant measurement, label, phase, or status field. |
| power_core_W | power_core_W | retained | Scientifically relevant measurement, label, phase, or status field. |
| power_uncore_W | power_uncore_W | retained | Scientifically relevant measurement, label, phase, or status field. |
| power_dram_W | power_dram_W | retained | Scientifically relevant measurement, label, phase, or status field. |
| cpu_util_pct | cpu_util_pct | retained | Scientifically relevant measurement, label, phase, or status field. |
| cpu_freq_MHz | cpu_freq_MHz | retained | Scientifically relevant measurement, label, phase, or status field. |
| cpu_temp_C | cpu_temp_C | retained | Scientifically relevant measurement, label, phase, or status field. |
| mem_percent | mem_percent | retained | Scientifically relevant measurement, label, phase, or status field. |
| status | status | retained | Scientifically relevant measurement, label, phase, or status field. |

## Processed sequence interface

`window_sequences.npz` contains key `X` with shape `(40163, 50, 7)` and dtype `float32`. Channel order is package, core, uncore, and DRAM power followed by CPU utilization, frequency, and temperature. Load it with `allow_pickle=False`.

## Engineered features

| Feature | Source channel | Statistic | Unit | Definition |
| --- | --- | --- | --- | --- |
| power_pkg_W__mean | power_pkg_W | mean | W | Arithmetic mean over 50 samples. |
| power_pkg_W__std | power_pkg_W | std | W | Population standard deviation (ddof=0) over 50 samples. |
| power_pkg_W__min | power_pkg_W | min | W | Minimum over 50 samples. |
| power_pkg_W__max | power_pkg_W | max | W | Maximum over 50 samples. |
| power_pkg_W__median | power_pkg_W | median | W | Median over 50 samples. |
| power_pkg_W__p10 | power_pkg_W | p10 | W | 10th percentile over 50 samples. |
| power_pkg_W__p90 | power_pkg_W | p90 | W | 90th percentile over 50 samples. |
| power_pkg_W__iqr | power_pkg_W | iqr | W | 75th percentile minus 25th percentile. |
| power_pkg_W__slope | power_pkg_W | slope | W/s | Covariance/variance linear slope against relative elapsed seconds. |
| power_pkg_W__last_minus_first | power_pkg_W | last_minus_first | W | Last sample value minus first sample value. |
| power_pkg_W__mean_abs_diff | power_pkg_W | mean_abs_diff | W | Mean absolute difference between adjacent samples. |
| power_core_W__mean | power_core_W | mean | W | Arithmetic mean over 50 samples. |
| power_core_W__std | power_core_W | std | W | Population standard deviation (ddof=0) over 50 samples. |
| power_core_W__min | power_core_W | min | W | Minimum over 50 samples. |
| power_core_W__max | power_core_W | max | W | Maximum over 50 samples. |
| power_core_W__median | power_core_W | median | W | Median over 50 samples. |
| power_core_W__p10 | power_core_W | p10 | W | 10th percentile over 50 samples. |
| power_core_W__p90 | power_core_W | p90 | W | 90th percentile over 50 samples. |
| power_core_W__iqr | power_core_W | iqr | W | 75th percentile minus 25th percentile. |
| power_core_W__slope | power_core_W | slope | W/s | Covariance/variance linear slope against relative elapsed seconds. |
| power_core_W__last_minus_first | power_core_W | last_minus_first | W | Last sample value minus first sample value. |
| power_core_W__mean_abs_diff | power_core_W | mean_abs_diff | W | Mean absolute difference between adjacent samples. |
| power_uncore_W__mean | power_uncore_W | mean | W | Arithmetic mean over 50 samples. |
| power_uncore_W__std | power_uncore_W | std | W | Population standard deviation (ddof=0) over 50 samples. |
| power_uncore_W__min | power_uncore_W | min | W | Minimum over 50 samples. |
| power_uncore_W__max | power_uncore_W | max | W | Maximum over 50 samples. |
| power_uncore_W__median | power_uncore_W | median | W | Median over 50 samples. |
| power_uncore_W__p10 | power_uncore_W | p10 | W | 10th percentile over 50 samples. |
| power_uncore_W__p90 | power_uncore_W | p90 | W | 90th percentile over 50 samples. |
| power_uncore_W__iqr | power_uncore_W | iqr | W | 75th percentile minus 25th percentile. |
| power_uncore_W__slope | power_uncore_W | slope | W/s | Covariance/variance linear slope against relative elapsed seconds. |
| power_uncore_W__last_minus_first | power_uncore_W | last_minus_first | W | Last sample value minus first sample value. |
| power_uncore_W__mean_abs_diff | power_uncore_W | mean_abs_diff | W | Mean absolute difference between adjacent samples. |
| power_dram_W__mean | power_dram_W | mean | W | Arithmetic mean over 50 samples. |
| power_dram_W__std | power_dram_W | std | W | Population standard deviation (ddof=0) over 50 samples. |
| power_dram_W__min | power_dram_W | min | W | Minimum over 50 samples. |
| power_dram_W__max | power_dram_W | max | W | Maximum over 50 samples. |
| power_dram_W__median | power_dram_W | median | W | Median over 50 samples. |
| power_dram_W__p10 | power_dram_W | p10 | W | 10th percentile over 50 samples. |
| power_dram_W__p90 | power_dram_W | p90 | W | 90th percentile over 50 samples. |
| power_dram_W__iqr | power_dram_W | iqr | W | 75th percentile minus 25th percentile. |
| power_dram_W__slope | power_dram_W | slope | W/s | Covariance/variance linear slope against relative elapsed seconds. |
| power_dram_W__last_minus_first | power_dram_W | last_minus_first | W | Last sample value minus first sample value. |
| power_dram_W__mean_abs_diff | power_dram_W | mean_abs_diff | W | Mean absolute difference between adjacent samples. |
| cpu_util_pct__mean | cpu_util_pct | mean | % | Arithmetic mean over 50 samples. |
| cpu_util_pct__std | cpu_util_pct | std | % | Population standard deviation (ddof=0) over 50 samples. |
| cpu_util_pct__min | cpu_util_pct | min | % | Minimum over 50 samples. |
| cpu_util_pct__max | cpu_util_pct | max | % | Maximum over 50 samples. |
| cpu_util_pct__median | cpu_util_pct | median | % | Median over 50 samples. |
| cpu_util_pct__p10 | cpu_util_pct | p10 | % | 10th percentile over 50 samples. |
| cpu_util_pct__p90 | cpu_util_pct | p90 | % | 90th percentile over 50 samples. |
| cpu_util_pct__iqr | cpu_util_pct | iqr | % | 75th percentile minus 25th percentile. |
| cpu_util_pct__slope | cpu_util_pct | slope | %/s | Covariance/variance linear slope against relative elapsed seconds. |
| cpu_util_pct__last_minus_first | cpu_util_pct | last_minus_first | % | Last sample value minus first sample value. |
| cpu_util_pct__mean_abs_diff | cpu_util_pct | mean_abs_diff | % | Mean absolute difference between adjacent samples. |
| cpu_freq_MHz__mean | cpu_freq_MHz | mean | MHz | Arithmetic mean over 50 samples. |
| cpu_freq_MHz__std | cpu_freq_MHz | std | MHz | Population standard deviation (ddof=0) over 50 samples. |
| cpu_freq_MHz__min | cpu_freq_MHz | min | MHz | Minimum over 50 samples. |
| cpu_freq_MHz__max | cpu_freq_MHz | max | MHz | Maximum over 50 samples. |
| cpu_freq_MHz__median | cpu_freq_MHz | median | MHz | Median over 50 samples. |
| cpu_freq_MHz__p10 | cpu_freq_MHz | p10 | MHz | 10th percentile over 50 samples. |
| cpu_freq_MHz__p90 | cpu_freq_MHz | p90 | MHz | 90th percentile over 50 samples. |
| cpu_freq_MHz__iqr | cpu_freq_MHz | iqr | MHz | 75th percentile minus 25th percentile. |
| cpu_freq_MHz__slope | cpu_freq_MHz | slope | MHz/s | Covariance/variance linear slope against relative elapsed seconds. |
| cpu_freq_MHz__last_minus_first | cpu_freq_MHz | last_minus_first | MHz | Last sample value minus first sample value. |
| cpu_freq_MHz__mean_abs_diff | cpu_freq_MHz | mean_abs_diff | MHz | Mean absolute difference between adjacent samples. |
| cpu_temp_C__mean | cpu_temp_C | mean | degC | Arithmetic mean over 50 samples. |
| cpu_temp_C__std | cpu_temp_C | std | degC | Population standard deviation (ddof=0) over 50 samples. |
| cpu_temp_C__min | cpu_temp_C | min | degC | Minimum over 50 samples. |
| cpu_temp_C__max | cpu_temp_C | max | degC | Maximum over 50 samples. |
| cpu_temp_C__median | cpu_temp_C | median | degC | Median over 50 samples. |
| cpu_temp_C__p10 | cpu_temp_C | p10 | degC | 10th percentile over 50 samples. |
| cpu_temp_C__p90 | cpu_temp_C | p90 | degC | 90th percentile over 50 samples. |
| cpu_temp_C__iqr | cpu_temp_C | iqr | degC | 75th percentile minus 25th percentile. |
| cpu_temp_C__slope | cpu_temp_C | slope | degC/s | Covariance/variance linear slope against relative elapsed seconds. |
| cpu_temp_C__last_minus_first | cpu_temp_C | last_minus_first | degC | Last sample value minus first sample value. |
| cpu_temp_C__mean_abs_diff | cpu_temp_C | mean_abs_diff | degC | Mean absolute difference between adjacent samples. |
| mean_core_to_pkg_ratio | power_core_W / power_pkg_W | mean | ratio | Mean of the channel-to-package-power ratio; package magnitudes below 1e-6 use 1e-6 as denominator. |
| std_core_to_pkg_ratio | power_core_W / power_pkg_W | std | ratio | Std of the channel-to-package-power ratio; package magnitudes below 1e-6 use 1e-6 as denominator. |
| mean_uncore_to_pkg_ratio | power_uncore_W / power_pkg_W | mean | ratio | Mean of the channel-to-package-power ratio; package magnitudes below 1e-6 use 1e-6 as denominator. |
| std_uncore_to_pkg_ratio | power_uncore_W / power_pkg_W | std | ratio | Std of the channel-to-package-power ratio; package magnitudes below 1e-6 use 1e-6 as denominator. |
| mean_dram_to_pkg_ratio | power_dram_W / power_pkg_W | mean | ratio | Mean of the channel-to-package-power ratio; package magnitudes below 1e-6 use 1e-6 as denominator. |
| std_dram_to_pkg_ratio | power_dram_W / power_pkg_W | std | ratio | Std of the channel-to-package-power ratio; package magnitudes below 1e-6 use 1e-6 as denominator. |

## Resolution and missing-value semantics

`resolution_label_basis` distinguishes controlled source metadata, operator-recorded VLC labels, unverified requested/recorded YouTube labels, and non-applicable workloads. `not_applicable` means a field does not apply; `unknown` means it applies but was unavailable. Blank label values are not permitted.

## Manifests and splits

`trace_manifest.csv` is the authoritative trace index. Canonical split directories contain `assignments.csv`, three `*_files.csv` files, three `*_windows.csv` files, and `split_summary.json`. Result experiments reference these files by release-relative path and SHA-256 rather than copying them.
