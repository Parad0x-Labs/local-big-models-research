"""What one Ollama model holds at 8K, 16K and 32K context on this Mac, measured directly through the Ollama API.

For each window: a short warm call (load, not timed), a short timed call, then a FILLED call whose
prompt takes about 60% of the window (numbered notes with one fact to find), so the table shows
decode speed with an empty and a full cache, prompt reading speed, memory loaded and on the GPU
(/api/ps), swap used (sysctl vm.swapusage) and whether the fact came back. Each window is a new
Ollama runner, so Ollama reloads the model between windows by itself.

A window whose short call is under 3 tok/s with under half of the model on the GPU is swapping:
its filled call is skipped so the run does not take hours.

Python 3.9+ standard library only. Run it alone, with other heavy apps idle. It sends no
keep_alive and never unloads anything itself.

Usage:
  python3 -I ollama_context_probe.py <ollama base url> <model> <out.json> [num_ctx ...]
Example:
  python3 -I ollama_context_probe.py http://127.0.0.1:11434 \\
      hf.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q3_K_M ctx-q3.json 8192 16384 32768
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

SHORT = "Explain how ocean tides work, in about 200 words, for someone who never studied physics."
GIB = 1024.0 ** 3
COLOURS = ["red", "blue", "green", "grey", "white", "black", "yellow", "orange"]
THINGS = ["crate", "box", "drawer", "shelf", "bag", "bin", "case", "tray"]
NEEDLE_NOTE = 7


def _post(base: str, body: dict) -> dict:
    req = urllib.request.Request(base + "/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read())


def _generate(base: str, model: str, prompt: str, num_ctx: int, num_predict: int) -> dict:
    body = {"model": model, "prompt": prompt, "stream": False, "think": False,
            "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0, "seed": 1}}
    t0 = time.time()
    try:
        data = _post(base, body)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            raise
        body.pop("think", None)  # a model with no thinking switch refuses the key
        data = _post(base, body)
    ev, ed = data.get("eval_count") or 0, data.get("eval_duration") or 0
    pc, pd = data.get("prompt_eval_count") or 0, data.get("prompt_eval_duration") or 0
    return {
        "wall_s": round(time.time() - t0, 1),
        "load_s": round((data.get("load_duration") or 0) / 1e9, 1),
        "prompt_tokens": pc,
        "prompt_tok_s": round(pc / (pd / 1e9), 1) if pd else None,
        "gen_tokens": ev,
        "tok_s": round(ev / (ed / 1e9), 1) if ed else None,
        "answer": (data.get("response") or "")[:300],
    }


def _ps(base: str, model: str) -> dict:
    with urllib.request.urlopen(base + "/api/ps", timeout=10) as resp:
        rows = json.loads(resp.read()).get("models") or []
    for m in rows:
        if (m.get("name") or m.get("model")) == model:
            size, vram = float(m.get("size") or 0), float(m.get("size_vram") or 0)
            return {"size_gib": round(size / GIB, 2), "vram_gib": round(vram / GIB, 2),
                    "gpu_share": round(vram / size, 3) if size else None,
                    "context_length": m.get("context_length")}
    return {"size_gib": None, "vram_gib": None, "gpu_share": None, "context_length": None,
            "loaded": [m.get("name") for m in rows]}


def _swap() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:  # not macOS, or sysctl missing: not fatal
        return ""


def _filled_prompt(num_ctx: int) -> str:
    # One note is about 22 tokens; fill about 60% of the window (under the window even at 25 a note), the rest is room for the answer.
    count = max(20, int(num_ctx * 0.60 / 22))
    lines = []
    for i in range(count):
        if i == NEEDLE_NOTE:
            lines.append("Note %d: the violet crate in room 913 holds 4127 brass bolts for the harbour gate." % i)
        else:
            lines.append("Note %d: the %s %s in room %d holds %d small parts for job %d." % (
                i, COLOURS[i % 8], THINGS[(i * 3) % 8], 100 + (i * 37) % 800, (i * 53) % 900 + 10, i))
    return ("Here are my storage notes.\n\n" + "\n".join(lines) +
            "\n\nQuestion: how many brass bolts are in the violet crate, and in which room is it? "
            "Then list three other notes you can see, by number.")


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    base, model, out_path = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    windows = [int(x) for x in sys.argv[4:]] or [8192, 16384, 32768]
    rows = []
    for num_ctx in windows:
        row = {"num_ctx": num_ctx, "swap_before": _swap()}
        try:
            row["warm"] = _generate(base, model, SHORT, num_ctx, 32)
            row["short"] = _generate(base, model, SHORT, num_ctx, 256)
            row["ps"] = _ps(base, model)
            share = row["ps"].get("gpu_share") or 0
            if (row["short"].get("tok_s") or 0) < 3 and share < 0.5:
                row["filled"] = {"skipped": "swapping: under 3 tok/s with under half on the GPU"}
            else:
                row["filled"] = _generate(base, model, _filled_prompt(num_ctx), num_ctx, 200)
                row["filled"]["found_fact"] = ("4127" in row["filled"]["answer"]
                                               and "913" in row["filled"]["answer"])
                row["ps_filled"] = _ps(base, model)
        except Exception as exc:  # a refused or failed window is data
            row["error"] = "%s: %s" % (type(exc).__name__, exc)
        row["swap_after"] = _swap()
        rows.append(row)
        print(json.dumps({k: row.get(k) for k in ("num_ctx", "ps", "error")}), flush=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"model": model, "windows": rows}, fh, indent=1)
    print("\nmodel: %s" % model)
    print("| num_ctx | loaded GiB | on GPU GiB | tok/s empty | prompt tokens | prompt tok/s | tok/s full | fact found | swap after |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        ps, short, filled = row.get("ps") or {}, row.get("short") or {}, row.get("filled") or {}
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            row["num_ctx"], ps.get("size_gib"), ps.get("vram_gib"), short.get("tok_s", row.get("error", "-")),
            filled.get("prompt_tokens", "-"), filled.get("prompt_tok_s", "-"),
            filled.get("tok_s", filled.get("skipped", "-")), filled.get("found_fact", "-"), row["swap_after"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
