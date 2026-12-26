"""Stand-in for `python -m pipeline.audio --serve` (same line protocol, no models) for the tests."""
import json
import os
import sys

import numpy as np

print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    x = np.load(line.strip())
    print(json.dumps({"tested": True, "pid": os.getpid(), "shape": list(x.shape)}), flush=True)
