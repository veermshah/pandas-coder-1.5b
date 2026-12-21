import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, eval_bench as E

src = json.load(open("train.json", encoding="utf-8"))
kept = []
for ex in src:
    q = (ex.get("query") or "").strip()
    if not q or not q.startswith(("result", "count")):
        continue
    tables = E.parse_schema(ex["input"])
    if not tables:
        continue
    try:
        env = E.build_env(tables, q)
        val = E.exec_in(env, q)          # must execute cleanly
        _ = E.canon(val)                 # must be canonicalizable
    except Exception:
        continue
    kept.append({"input": ex["input"], "query": q})

with open("train_clean.json", "w", encoding="utf-8") as f:
    json.dump(kept, f)
print(f"kept {len(kept)} / {len(src)} ({100*len(kept)/len(src):.1f}%)")
