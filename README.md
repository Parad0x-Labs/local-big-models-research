# Big MoE models on a 24 GB Mac: what we measured

Research notes from the VOOL team, November 2026. Every number below was measured on one machine, end to end, with repeats. Nothing is interpolated. Where something failed, it is listed too.

**Question:** how big a local model can a normal Mac run at a usable speed, and does keeping the most-used parts in RAM while streaming the rest from SSD help?

**Short answer:**
- If the model fits in the GPU's memory, keep all of it there. A 30B-A3B ran at about 30 tok/s that way.
- A hot/cold split (popular weights in RAM, the rest streamed from disk) lost to plain full residency every time we measured it.
- When the model does not fit (an 80B, 36.5 GiB file on 24 GB), the best result came from letting the OS page cache handle it (llama.cpp mmap, CPU, `--no-repack`): about 15 tok/s.
- Speed follows bytes read per token. Cleverer prefetching did not beat that; fewer bytes did.

## Setup
| | |
|---|---|
| Machine | Apple M4 iMac, 24 GB unified memory, Metal recommended working set 18.6 GiB |
| Storage | external NVMe, ~3.6 GiB/s sequential; internal ~3.4 GiB/s |
| Engines | Ollama 0.40.14, llama.cpp b9690 and b12284, MLX 0.32.4 |
| Models | Qwen3-30B-A3B (Q4_K_M, Q3_K_M, MLX 3-bit), Qwen3.5/3.6-35B-A3B Q3_K_M, Qwen3-Next-80B-A3B Q3_K_M |
| Speed | decode tok/s over 600-1,000 generated tokens, median of repeats, other apps closed unless noted |

## 1. Models that fit: keep them resident
| model / engine | file | placement | decode tok/s |
|---|---|---|---|
| Qwen3-30B-A3B Q4_K_M, Ollama, num_ctx 8192 | 18.2 GiB | 16.7 GiB on GPU | 30.2 (6 runs, 29.5-30.8) |
| Qwen3-30B-A3B Q3_K_M, Ollama, num_ctx 8192 | 13.6 GiB | all GPU | 29.4-31.4 (6 runs) |
| Qwen3-30B-A3B Q4_K_M, llama.cpp ngl 45 | 18.2 GiB | mostly GPU | 34.6 (6 runs) |
| Qwen3-30B-A3B 3-bit, MLX | 13.5 GiB peak | GPU | 23-26 |
| Qwen3.6-35B-A3B UD-Q3_K_M, llama.cpp | 15.8 GiB | all GPU | 29.8-29.9 |

Context length on the 30B Q3_K_M (Ollama, all on GPU, a real 60%-filled prompt with one fact to find):
| num_ctx | loaded | decode, empty | prompt | prefill | decode, full | fact found |
|---|---|---|---|---|---|---|
| 8,192 | 14.4 GiB | 34.6 | 6,265 tok | 253 tok/s | 27.1 | yes |
| 16,384 | 15.2 GiB | 32.8 | 12,706 tok | 172 tok/s | 19.6 | yes |
| 32,768 | 16.5 GiB | 33.1 | 25,633 tok | 129 tok/s | 16.7 | yes |

**Trap we hit:** Ollama's default context for this model (262,144) reserved 42.5 GiB, pushed it into swap, and decode fell to 0.5 tok/s. Same file, only `num_ctx` changed. Set the context size explicitly.

## 2. The hot/cold split: measured, then dropped
We built a split runtime on llama.cpp: the most-used routed weights (picked from routing traces) kept resident on the GPU or in RAM, the rest read on demand from the file, with correctness checks on every build.
| model | best split config | split tok/s | resident or plain tok/s |
|---|---|---|---|
| 30B-A3B | hot set, all on CPU, v2 kernels | 4.57 (v1 1.08) | 30-35 resident |
| 35B-A3B | cold on CPU (`-ot`), 64 hot | 14.31 | 17.90 all-GPU |
| 80B-A3B | split99 / split32 / split16 | 3.51-4.25 | 15 plain mmap CPU (section 3) |

Why it lost: every layer that crosses GPU and CPU adds a sync (about 0.35 ms per layer pair, ~14 ms per token on the 35B), and the GPU's help on hot weights was only 1-7 ms per token.

What the routing traces showed:
- Routing is far from random (21.7x random coherence on the 80B), and 40-67% of routed weights were never used on our prompts.
- But a fixed "most-used" set picked on other topics covered only ~40% of picks on new topics and missed **325 MiB per token**.
- A plain recency cache (the OS page cache, ~12 GiB) missed only **34-40 MiB per token**.

So: routing changes with the topic. A recency cache follows it; a fixed hot set does not.

## 3. A model bigger than RAM: Qwen3-Next-80B-A3B (36.5 GiB) on 24 GB
llama.cpp, CPU, weights memory-mapped from the external SSD, 1,000 tokens, median of the last 800.
| configuration | decode tok/s |
|---|---|
| stock llama.cpp | **1.07** |
| `--no-repack` | **14.8** (3 runs: 13.07 / 14.85 / 14.80) |
| `--no-repack`, 6 threads | 14.5-15.1 (8 runs); up to 15.6 |
| + warm 6 / 10 / 14 GiB at load | 15.1-16.7 (prefill 4x faster; decode unchanged) |
| + residency check per token (mincore) | 12.0 |
| + read-ahead hints at routing time | no gain |
| + next-layer routing prediction with background reads | 8.7-14.7 (worse) |

**The repack cliff.** On ARM CPUs with i8mm, llama.cpp copies Q4_K-type weights into a repacked buffer at load. On a model bigger than RAM that copy (14.6 GB here) goes straight to swap: 16,822 major faults per token and 1.07 tok/s. `--no-repack` keeps the weights file-backed, so the OS can evict and reload them, and decode goes 14x faster. Anyone running a model larger than free RAM on Apple Silicon CPU should check this first.

Where the 80B token time goes (68.5 ms median): routed weights 41.5 ms (about 24 ms of it is page-fault delivery), dense layers 21.8 ms, the rest ~7 ms. The dense part alone caps the CPU path near 16 tok/s whatever the storage does.

SSD reads (F_NOCACHE): a 16 KiB read takes 0.055 ms at queue depth 1 (0.018 ms at QD8); a 1.3 MiB slice takes 0.53 ms (2.57 GB/s) at QD1 and 0.28 ms (4.9 GB/s) at QD8.

## 4. Ideas that did not work (all measured)
| idea | result |
|---|---|
| speculative decoding with MTP / drafts on the 30B-35B (GPU) | 1.12-1.19x, under our 1.3x bar; on the 80B CPU path a 5-position verify costs 3.69x one token, so it loses |
| using fewer routed weights per token (K 10 -> 2) | faster, but a different output distribution: rejected |
| speculative truncation (draft with K=2, verify K=10) | acceptance 0.21 of 4; 3.09 vs 10.74 tok/s |
| caching routed-weight outputs for similar inputs | input similarity 0.52 between consecutive tokens: no reuse |
| rebuilding rarely used weights from neighbours, shared low-rank structure | no better than random / effective rank 118 of 128 |
| pinning (wiring) a hot set in memory | 1.92 tok/s and unstable desktop |
| mapping the whole 80B on Metal above the GPU working-set limit | crashed the machine; do not do this |

## 5. Rules we took from this
1. If the whole model plus context fits under the GPU working-set limit, run it all on the GPU.
2. If not, run it on the CPU with weights file-backed (`--no-repack`), lazy load, and let the OS cache decide. Don't pin a fixed hot set.
3. To go faster, read fewer bytes per token: a smaller active model or a lower-bit quantization. Prefetch tricks did not help.
4. Set the context size yourself. A huge default context can cost more than the model.
5. When you read a low-RAM claim, ask for: total bytes on disk, bytes read from storage per token, whether the OS file cache is counted, measured (not interpolated) tok/s on the target machine, and prefill time for a long prompt.

## Limits
One machine (24 GB M4). We did not measure 8 GB or 16 GB machines, Intel Macs, Linux page-cache behaviour, power draw or thermals. Conditions matter: memory pressure from other apps changed CPU-path speeds by up to 2.3x, so every number above is a median of repeats under recorded swap levels.

## Data
`data/results.csv` has the decode numbers above, one row per configuration. How each was measured, with commands: [METHODS.md](METHODS.md). Scripts: [scripts/](scripts).

Built by Parad0x Labs as part of [VOOL](https://github.com/Parad0x-Labs/vool). MIT licensed.
