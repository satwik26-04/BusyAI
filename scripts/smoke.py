"""Post-deploy smoke test.

    uv run python scripts/smoke.py https://busyai.onrender.com --commit <sha> --api-key <key>

1. Waits until /healthz reports the expected commit (Render builds take a few minutes, and the free
   instance may be asleep), so the test never passes against the previous deploy.
2. Checks /readyz.
3. Sends one sample request and expects a decision or a pending review, never an error.
"""

import argparse
import sys
import time

import httpx

SAMPLE = {
    "text": "8 standard business laptops from Altora Systems for 8,800 EUR, needed by 2027-02-15.",
    "cost_center": "CC-1001",
    "requester": "smoke-test",
}


def wait_for_commit(client: httpx.Client, commit: str | None, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    last = "no answer"
    while time.monotonic() < deadline:
        try:
            r = client.get("/healthz", timeout=30)
            if r.status_code == 200:
                live = r.json().get("commit")
                if commit is None or live == commit:
                    print(f"healthz ok, version {r.json().get('version')}, commit {live}")
                    return
                last = f"still on commit {live}"
            else:
                last = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last = type(exc).__name__
        time.sleep(15)
    raise SystemExit(f"deploy did not go live within {timeout_s}s ({last})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--commit", default=None, help="wait for this git commit to be live")
    ap.add_argument("--api-key", default=None, help="SERVICE_API_KEYS entry for the sample request")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    with httpx.Client(base_url=args.url.rstrip("/"), follow_redirects=True) as client:
        wait_for_commit(client, args.commit, args.timeout)

        ready = client.get("/readyz", timeout=60)
        body = ready.json()
        print(f"readyz {ready.status_code}: {body.get('status')}, models {body.get('model_chain')}")
        if ready.status_code != 200:
            print(body, file=sys.stderr)
            return 1

        if not args.api_key:
            print("no --api-key: skipping the sample request")
            return 0
        r = client.post("/requests", json=SAMPLE, headers={"X-API-Key": args.api_key}, timeout=180)
        run = r.json()
        print(f"sample request: HTTP {r.status_code}, status {run.get('status')}")
        if r.status_code not in (200, 202) or run.get("status") == "failed":
            print(run, file=sys.stderr)
            return 1
        decision = (run.get("result") or {}).get("decision") or (run.get("pending") or {}).get(
            "draft"
        )
        if decision:
            print(f"recommendation: {decision.get('recommendation')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
