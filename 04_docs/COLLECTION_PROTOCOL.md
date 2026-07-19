# Collection Protocol

VideoRAPL was collected on an ASUS VivoBook X571GT/F571GT-family laptop with an Intel Core i5-8300H (four cores, eight threads) under Ubuntu 24.04 LTS. Collection read package, core, uncore, and DRAM Intel RAPL energy counters through `/sys/class/powercap/` at a target interval of 100 ms and recorded CPU utilization, current frequency, temperature, and memory utilization.

Every trace contains warmup, active, and cooldown phases; the standard warmup and cooldown were 10 seconds. Controlled FFmpeg captures cover decode, encode, and H.264-to-target transcode workloads over 11 source-video groups. Manual captures cover VLC, YouTube, Twitch, TikTok, browser, idle, and VPN conditions. Only active-phase samples enter model windows.

RAPL values represent processor domains, not wall-plug or whole-system energy. The `uncore` domain must not be described as dedicated-GPU power. The collection scripts retain Linux powercap paths because those are required hardware interfaces.
