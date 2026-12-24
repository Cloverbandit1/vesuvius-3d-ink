"""Average the 'model' weights of two or more checkpoints (same way as checkpoints/soup_run4_run5.pt)."""
import sys, torch
out = sys.argv[1]
srcs = sys.argv[2:]
cks = [torch.load(s, map_location="cpu", weights_only=False) for s in srcs]
sds = [c["model"] for c in cks]
avg = {}
for k in sds[0]:
    v0 = sds[0][k]
    if v0.dtype.is_floating_point:
        acc = torch.zeros_like(v0, dtype=torch.float32)
        for sd in sds:
            acc += sd[k].float()
        avg[k] = (acc / len(sds)).to(v0.dtype)
    else:
        avg[k] = v0.clone()
from pathlib import Path
torch.save(dict(model=avg, step=cks[0].get("step"), ink_auroc=None,
                sources=[Path(s).name for s in srcs], weights=[1 / len(sds)] * len(sds)), out)
print("saved", out, "from", srcs)
