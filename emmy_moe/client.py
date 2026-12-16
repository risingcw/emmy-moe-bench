"""Strict local vLLM completions client and paired run summaries."""

import hashlib
import json
import statistics
import time
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "Qwen/Qwen3-30B-A3B-FP8"
MODEL_REV = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
OPENER = build_opener(ProxyHandler({}))


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def parse_stream(lines, start, expected, clock=time.perf_counter):
    ids = []
    first = last = total = None
    first_count = 0
    for line in lines:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("unexpected SSE record")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        message = json.loads(payload)
        if message.get("error"):
            raise ValueError("inference failed")
        if message.get("usage"):
            total = message["usage"]["completion_tokens"]
        for choice in message.get("choices", []):
            if choice.get("index") != 0 or choice.get("finish_reason") == "error":
                raise ValueError("unexpected choice")
            chunk = choice.get("token_ids") or []
            if chunk:
                if not isinstance(chunk, list) or any(
                    type(t) is not int or t < 0 for t in chunk
                ):
                    raise ValueError("invalid token ids")
                last = clock()
                if first is None:
                    first, first_count = last, len(chunk)
                ids.extend(chunk)
    else:
        raise ValueError("stream interrupted before [DONE]")
    end = clock()
    if total != expected or len(ids) != expected:
        raise ValueError(
            f"expected {expected} tokens, got {len(ids)} IDs and usage={total}"
        )
    if first is None or last <= first or first < start or end < last:
        raise ValueError("need at least two distinct token delivery times")
    return {
        "tokens": len(ids),
        "tokens_sha256": digest(ids),
        "request_s": end - start,
        "first_token_ms": (first - start) * 1000,
        "first_chunk_tokens": first_count,
        "post_first_tok_s": (len(ids) - first_count) / (last - first),
    }


def request(port, prompt, tokens):
    body = {
        "model": MODEL,
        "prompt": prompt,
        "temperature": 0,
        "seed": 42,
        "n": 1,
        "max_tokens": tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    req = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    with OPENER.open(req, timeout=300) as stream:
        return parse_stream(stream, start, tokens)


def summarize(rows, hourly=None):
    """Compare two independent launches per policy. Refuse unequal output or unbalanced runs."""
    if not rows:
        raise ValueError("no measurements")
    launches = {}
    for row in rows:
        group = launches.setdefault(row["launch"], {})
        key = (row["workload"], row["prompt_sha256"], row["repeat"])
        if key in group:
            raise ValueError("duplicate observation")
        group[key] = row
    if sorted(launches) != [0, 1, 2, 3]:
        raise ValueError("expected four server launches")
    ref = launches[0]
    for i, policy in enumerate(["checkpoint", "profiled", "profiled", "checkpoint"]):
        current = launches[i]
        if set(current) != set(ref):
            raise ValueError("incomplete pairing")
        for key, row in current.items():
            if (
                row["policy"] != policy
                or row["tokens"] != ref[key]["tokens"]
                or row["tokens_sha256"] != ref[key]["tokens_sha256"]
            ):
                raise ValueError(f"policy or token mismatch in launch {i} for {key}")
    result = {}
    for workload in sorted({r["workload"] for r in rows}):
        by_policy = {}
        for policy in ("checkpoint", "profiled"):
            subset = [
                r for r in rows if r["workload"] == workload and r["policy"] == policy
            ]
            throughput = sum(r["tokens"] for r in subset) / sum(
                r["request_s"] for r in subset
            )
            by_policy[policy] = {
                "n": len(subset),
                "median_first_token_ms": statistics.median(
                    r["first_token_ms"] for r in subset
                ),
                "median_post_first_tok_s": statistics.median(
                    r["post_first_tok_s"] for r in subset
                ),
                "serial_request_tok_s": throughput,
            }
            if hourly is not None:
                by_policy[policy]["estimated_usd_per_million_at_load"] = (
                    hourly * 1e6 / (3600 * throughput)
                )
        pairs = []
        for base, test in [(0, 1), (3, 2)]:
            for key in ref:
                if key[0] == workload:
                    pairs.append(
                        launches[test][key]["post_first_tok_s"]
                        / launches[base][key]["post_first_tok_s"]
                    )
        by_policy["median_paired_rate_ratio"] = statistics.median(pairs)
        result[workload] = by_policy
    return result
