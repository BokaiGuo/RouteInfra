"""Caller-owned exact oracle: compare every output byte, including timed runs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

cases = json.loads(Path(__file__).with_name("cases.json").read_text())
group = sys.argv[2]
count = int(os.environ.get("ROUTEINFRA_PROFILE_BATCH_COUNT", "1")) if group == "bench" else 1
for _ in range(count):
    for n, seed, expected in cases[group]:
        output = subprocess.check_output([sys.argv[1], str(n), str(seed)])
        if hashlib.sha256(output).hexdigest() != expected:
            sys.exit(f"wrong matrix: n={n}, seed={seed}")
