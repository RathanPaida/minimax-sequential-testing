"""Export the six-look fits without external data."""

import json
import base64
import zlib
from grid import Trial, OUT
from scalar import Trees

G = (10, 12, 15, 17, 18, 19)
if __name__ == "__main__":
    doc = dict(grid=G, quota=15, cap=2)
    for mode in ["composition", "scalar"]:
        t = Trial(G, mode) if mode == "composition" else Trees(G)
        t.archive()
        p, s, r = t.metrics(t.cast)
        t.fit(s, [(r, 0.345)])
        x = t.fit(p, [(s, 15), (r, 0.345)])[: t.m]
        assert abs(s @ x - 15) < 1e-6 and abs(r @ x - 0.345) < 1e-6
        doc["states"] = t.states
        doc[mode] = x.reshape(len(G), -1).tolist()
        if mode == "scalar":
            doc["trees"] = [
                (float(w), base64.b64encode(zlib.compress(v.tobytes())).decode())
                for w, v in zip(t.mixture, t.codes)
                if w > 0
            ]
            assert sum(w for w, _ in doc["trees"]) <= 1 + 1e-8
        print(mode, p @ x, max(t.risk @ x))
    candidate = (json.dumps(doc, indent=1) + "\n").encode()
    if candidate != (OUT / "policies.json").read_bytes():
        raise ValueError(
            "Re-fit differs from the public file. Frozen policies preserved."
        )
    print("Re-fit reproduces the publicly fixed policy file exactly.")
