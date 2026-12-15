import glob
import sys

import numpy as np
import onnxruntime as ort

paths = sorted(glob.glob("weights/*.onnx"))
if not paths:
    sys.exit("no models found in weights/")

failed = False
for path in paths:
    try:
        session = ort.InferenceSession(path)
        inp = session.get_inputs()[0]
        # shortcut: dynamic dims (e.g. "batch") become 1; breaks if height/width are dynamic
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        out = session.run(None, {inp.name: np.random.rand(*shape).astype(np.float32)})[
            0
        ]
        assert np.isfinite(out).all(), "output has NaN/Inf"
        print(f"ok    {path}  {inp.shape} -> {out.shape}")
    except Exception as e:  # noqa: BLE001 - report every broken model, not just the firs
        failed = True
        print(f"FAIL  {path}: {e}")
sys.exit(1 if failed else 0)
