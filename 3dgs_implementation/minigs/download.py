"""Downloading big files over flaky connections."""
import time
import urllib.request
from pathlib import Path


def download(url, path, retries=30, timeout=60, chunk=1 << 20):
    """Download url to path, resuming a partial file and retrying when the connection drops."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = None
    for attempt in range(retries):
        have = path.stat().st_size if path.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                length = int(r.headers.get("Content-Length", 0))
                total = have + length if length else None
                last_report = time.time()
                with open(path, "ab" if have else "wb") as f:
                    while data := r.read(chunk):
                        f.write(data)
                        have += len(data)
                        if total and time.time() - last_report > 10:
                            print(f"  {have / 2**20:.0f} / {total / 2**20:.0f} MB", flush=True)
                            last_report = time.time()
            if total is None or have >= total:
                return path
        except (OSError, TimeoutError) as e:  # URLError, connection resets and timeouts
            print(f"  connection problem ({e}); retrying from {have / 2**20:.0f} MB", flush=True)
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"gave up downloading {url} after {retries} attempts")
