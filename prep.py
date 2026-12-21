import json, re, collections, os
from datasets import load_dataset

OUT = r"C:\Users\veermickey\projects\pandas-coder-1.5b"
ds = load_dataset("Rahima411/text-to-pandas")
print("splits:", {k: len(v) for k, v in ds.items()})

def lhs_var(code):
    # last top-level assignment target
    tgt = None
    for line in code.splitlines():
        m = re.match(r"\s*([A-Za-z_]\w*)\s*=", line)
        if m: tgt = m.group(1)
    return tgt

def n_tables(inp):
    return len(re.findall(r"Table Name:", inp))

for split in ["train", "test"]:
    rows = ds[split]
    lhs = collections.Counter()
    tbls = collections.Counter()
    firstword = collections.Counter()
    for r in rows:
        q = r["Pandas Query"] or ""
        lhs[lhs_var(q)] += 1
        tbls[n_tables(r["Input"] or "")] += 1
        fw = q.strip().split()[0] if q.strip() else ""
        firstword[fw] += 1
    print(f"\n=== {split} ({len(rows)}) ===")
    print("tables-per-input:", dict(sorted(tbls.items())))
    print("top LHS vars:", lhs.most_common(8))
    # save
    data = [{"input": r["Input"], "query": r["Pandas Query"]} for r in rows]
    with open(os.path.join(OUT, f"{split}.json"), "w", encoding="utf-8") as f:
        json.dump(data, f)

print("\n--- 6 sample rows (train) ---")
for i in [100, 5000, 20000, 40000, 55000, 57000]:
    r = ds["train"][i]
    print(f"\n[{i}] INPUT: {r['Input'][:220]}")
    print(f"     QUERY: {r['Pandas Query']}")
print("PREP_DONE")
