# Methods: how every number was measured

Everything ran on one machine: Apple M4 iMac, 24 GB unified memory (Metal recommended working set 18.6 GiB, 16 KiB pages), macOS, models on an external NVMe SSD. Work ran November 6-12, 2026.

## Ground rules for every run
- One heavy run at a time. Other heavy apps closed; the desktop stayed open as in normal use.
- Swap used and load average recorded before and after every run. Memory pressure from other apps changed CPU-path speeds by up to 2.3x, so runs are only compared when taken in the same memory state.
- Repeats, then medians. Arms (A vs B) are interleaved back to back, not run in blocks.
- Greedy decoding (temperature 0). Whenever an option claims to give the same output, its generated text is compared byte for byte with the reference on three gate prompts before its speed counts.
- New memory-heavy configs first run a 2-token probe while swap is watched, and abort on swap growth.

## Prompts
Long-form, neutral prompts, so decode runs 600-1,000 tokens:
- *radio*: "A detailed field guide to amateur radio for beginners: licensing, choosing a first transceiver, antennas for small yards, propagation and the solar cycle, operating etiquette, logging, and building a simple dipole step by step."
- *hydro*: "Field manual for a small hydroelectric scheme. Walk through site survey and head measurement, flow duration curves, penstock sizing and friction losses, turbine choice between Pelton, Turgo and crossflow, generator and load controller, grid or battery connection, fish passage and permitting, and an annual maintenance checklist."
- Gate prompts for exactness: timber-frame barn raising, a sourdough starter through summer and winter, the life cycle of a river delta.

## 1. Ollama speed (section 1 of the README)
`scripts/ollama_speed.py`: 3 repeats x 2 prompts, `num_predict` 600, temperature 0, seed 1, thinking off. tok/s = `eval_count / eval_duration` from Ollama's own response. GPU share = `size_vram / size` from `/api/ps` while loaded. The model is unloaded between models.
```
OLLAMA_SPEED_NUM_CTX=8192 python3 scripts/ollama_speed.py qwen3:30b-a3b
```
With `OLLAMA_SPEED_NUM_CTX` unset, Ollama picks its own default context (262,144 for this model), which is how we found the 42.5 GiB / 0.5 tok/s case.

## 2. Context length (README section 1, second table)
`scripts/ollama_context_probe.py`: for each window (8K, 16K, 32K) a warm call, a short timed call (empty cache), then a filled call whose prompt takes about 60% of the window: numbered notes with one fact to find. It records decode speed empty and full, prompt reading speed, memory loaded and on the GPU, swap, and whether the fact came back.
```
python3 -I scripts/ollama_context_probe.py http://127.0.0.1:11434 \
    hf.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q3_K_M ctx-q3.json 8192 16384 32768
```

## 3. llama.cpp runs (README sections 1-3)
- Build b9690 (and b12284 for the newer-build comparison), Metal on, BLAS off (BLAS broke benchmark runs in our build).
- Decode speed = median tok/s over the last 800 of 1,000 generated tokens, from per-token timestamps, so load and warm-up don't count.
- 80B CPU runs (the 14.8 tok/s result):
```
llama-completion -m Qwen3-Next-80B-A3B-Q3_K_M.gguf --no-repack \
  -t 4 -c 2048 -b 256 -ngl 0 --no-op-offload -fa on --no-warmup --temp 0 -no-cnv -n 1000 -p "<radio prompt>"
```
  The stock arm is the same line without `--no-repack`. Thread counts 4, 6, 8 and 10 were run as separate arms. Context 2048 vs 8192 made no difference to decode.
- `--no-repack` gives a different (equally valid) Q4_K kernel path, so its greedy text leaves stock's at output token 55, 81 and 123 of the three gate prompts. It was then taken as the reference, and every later option was checked byte for byte against it.
- 30B on the GPU: Q4_K_M at `-ngl 45` (`-ngl 99`, every layer on the GPU, ran out of Metal memory on the first decode), Q3_K_M at `-ngl 99`, `-c 8192`.

## 4. Where the time goes
- Per-op timing inside llama.cpp's graph for one token (median of 1,000), grouped into routed-weight matmuls, dense matmuls, recurrent layers and the rest.
- Page faults: per-process counters (`ps -o pagein=`, plus major-fault counts per token). `vm_stat` is system-wide and gave us a wrong root cause once, so we don't use it for per-run numbers.
- GPU busy time: `powermetrics` with the per-process GPU column. Coarse, but independent of our own counters.

## 5. SSD read cost
`scripts/ssd_read_cost.py <model.gguf>`: reads with the OS cache bypassed (`F_NOCACHE`), random offsets never repeated: 16 KiB reads at queue depth 1 and 8, and 1.3 MiB reads (one routed-weight slice for one layer) at QD1 and QD8.

## 6. Routing traces and cache studies (README section 2)
- An engine hook logged the routed weight ids picked per token and per layer (6,192 records on the 80B, with equivalents for the 30B and 35B), across several topic domains.
- Coherence = how much more often consecutive tokens reuse the same ids than random picks would.
- Cache studies replay those traces through simulated caches at fixed byte budgets: LRU (what the OS page cache roughly does), LFU, a fixed set ranked by frequency on other topics, and the offline optimum (Belady). The result is bytes missed per token, held out by topic.

## 7. The hot/cold split runtime (README section 2)
Patches to llama.cpp b9690: a split GGUF where the chosen hot routed weights become separate tensors placed on the GPU (or kept resident), and cold ones stay file-backed. Kernels skip a sentinel id for weights that are not in a given tier. The file is reordered so GPU-bound tensors come first, which cut the GPU-mapped region from 36.5 to 10.2 GiB. Every split build passed a correctness gate before timing. Hot-set sizes of 16, 32, 64 and 128 per layer were measured, with cold weights on the CPU (`-ot`) or read from the file.

These patches are research quality and are not published here. Four of them fix real llama.cpp defects we hit (an unbounded scan in the scheduler, Metal sentinel handling in two kernels, a Q5_K repack abort), and we may send those upstream separately.

## Safety note
Configs whose Metal allocation went above the recommended working set (18.6 GiB here) crashed the whole machine three times, which is different from a clean out-of-memory error. Check the Metal buffer total from the load log before any long run.
