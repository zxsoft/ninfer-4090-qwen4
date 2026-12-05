# Community benchmark on NVIDIA GeForce RTX 4090

Measured on 2026-12-05 with `tools/strata_bench.py` (suite 1, 2 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4090, 24 GiB VRAM
- CPU: 13th Gen Intel(R) Core(TM) i9-13900KF (24 cores, 32 threads); installed RAM: 125.6 GiB; storage: zram0; nvme0n1 Lexar SSD ARES 4TB nvme
- OS: Linux 7.3.6-300.fc45.x86_64; GPU driver: 620.70.06; CUDA (driver supports up to): 13.5
- Strata: project 0.1.75.0, commit not a git checkout; engine 0.1.75.0
- GPU detail (after the run, near idle): power_limit_w=450.00, power_draw_w=266.25, pcie=gen4 x16, pstate=P2, temp_c=56.30
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py --long --runs 2` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 2 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 2 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 2 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 6 | not measured | 219.4 (217.8-227.1) | 0.11 (0.11-0.12) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 2 | 6340.8 (6281.2-6400.3) | not measured | 0.64 (0.64-0.65) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 2 | 6935.2 (6895.1-6975.4) | not measured | 2.33 (2.31-2.34) |
| agent session, follow-up turns | 15590 (15585-15594) at the last turn | see below | up to 64 | 2 | see below | 214.3 (208.3-234.7) | 0.53 (0.34-0.85) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14819) new tokens of the files are read once); first turn (nothing cached) first token: 0.24 s (0.20-0.28). Corpus: `repo_docs` (af07add01e94) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 2836.4 | 0.2 | 217.2 |
| 1 | 5705 | 576 | 5129 | 6092.2 | 0.854 | 211.2 |
| 2 | 7221 | 5751 | 1470 | 4445.1 | 0.34 | 209.5 |
| 3 | 10508 | 7277 | 3231 | 5783.1 | 0.569 | 226.9 |
| 4 | 12625 | 10557 | 2068 | 4989.1 | 0.424 | 213.1 |
| 5 | 15594 | 12668 | 2926 | 5634.5 | 0.53 | 216.4 |

### Skipped and failed

- skipped 32K: the context is 32768 tokens

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 19 s.
