import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.rag import retrieve

K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
qs = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
hit, rr, t0 = 0, 0.0, time.time()
for item in qs:
    keys = [(d.metadata["so_hieu"], d.metadata["dieu"]) for d, _ in retrieve(item["q"], k=K)]
    t = (item["so_hieu"], item["dieu"])
    if t in keys:
        hit += 1
        rr += 1 / (keys.index(t) + 1)
n = len(qs)
print(f"Recall@{K} = {hit/n:.2%} | MRR = {rr/n:.3f} | {(time.time()-t0)/n:.2f}s/câu")
