import argparse, asyncio, time, json, csv, os
import aiohttp
from statistics import mean

def token_count(s: str) -> int:
    # very rough token proxy
    return max(1, len(s.split()) // 0.75)

async def one_request(session, url, payload):
    t0 = time.perf_counter()
    async with session.post(url, json=payload) as resp:
        if payload.get("stream"):
            async for _ in resp.content:
                pass
        else:
            await resp.read()
    t1 = time.perf_counter()
    return t1 - t0

async def run_load(base_url: str, model: str, concurrency: int, requests: int, prompt_len: int, decode_tokens: int, adapter: str|None):
    prompt = " ".join(["lorem ipsum dolor sit amet"] * max(1, prompt_len // 5))
    payload = {
        "model": model,
        "messages": [{"role":"user","content":prompt}],
        "max_tokens": decode_tokens,
        "temperature": 0.2,
        "stream": False
    }
    headers = {}
    if adapter:
        headers["X-Adapter-Id"] = adapter
    latencies = []
    async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=None)) as session:
        sem = asyncio.Semaphore(concurrency)
        async def worker():
            async with sem:
                return await one_request(session, f"{base_url.rstrip('/')}/v1/chat/completions", payload)
        tasks = [asyncio.create_task(worker()) for _ in range(requests)]
        for t in tasks:
            latencies.append(await t)
    return latencies

def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--prom-url", default=None, help="Prometheus base URL, e.g. http://localhost:9090")
    ap.add_argument("--gpu-cost", type=float, default=None, help="USD per GPU-hour for cost/token calc")
    args = ap.parse_args()

    lats = await run_load(args.base_url, args.model, args.concurrency, args.requests, args.prompt_len, args.decode_tokens, args.adapter)
    p50 = sorted(lats)[len(lats)//2]
    p95 = sorted(lats)[int(len(lats)*0.95)-1]
    row = {
        "concurrency": args.concurrency,
        "requests": args.requests,
        "prompt_len": args.prompt_len,
        "decode_tokens": args.decode_tokens,
        "p50_latency_s": round(p50, 3),
        "p95_latency_s": round(p95, 3),
        "avg_latency_s": round(mean(lats), 3),
    }

    # Optionally query Prometheus for tokens/sec to compute cost/token
    if args.prom_url and args.gpu_cost:
        import requests, time
        now = int(time.time())
        q = 'rate(vllm:generation_tokens[2m])'
        r = requests.get(f"{args.prom_url.rstrip('/')}/api/v1/query", params={"query": q})
        tok_s = 0.0
        try:
            data = r.json()["data"]["result"]
            if data:
                tok_s = sum(float(x["value"][1]) for x in data)
        except Exception:
            pass
        if tok_s > 0:
            cost_per_token = args.gpu_cost / (tok_s * 3600.0)
            row["tokens_per_sec~prom"] = round(tok_s, 1)
            row["cost_per_token_usd"] = round(cost_per_token, 8)

    out_path = "bench/results.csv"
    write_csv(out_path, [row])
    print(f"Wrote {out_path}:", row)

if __name__ == "__main__":
    asyncio.run(main())
