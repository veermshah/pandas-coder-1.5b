"""Execution-accuracy eval for NL->pandas.

For each benchmark item we parse the schema in `Input`, synthesize a DataFrame
per table (injecting literals from the gold query so filters actually hit rows),
execute the GOLD pandas snippet and the PREDICTED snippet in a locked-down
namespace, and compare the resulting `result` objects by value.

Scored set = items whose GOLD runs AND returns a non-empty result (this excludes
the dataset's many broken/degenerate gold rows and trivial empty==empty matches).

Modes:
  --sanity  score GOLD as the prediction (harness self-test; should be ~100%).
  --base    evaluate the base model with no adapter.
  (default) evaluate the fine-tuned adapter.
"""
import os, re, json, ast, argparse, random
import numpy as np
import pandas as pd

TESTJSON = r"C:\Users\veermickey\projects\pandas-coder-1.5b\test.json"
ADAPTER_DEFAULT = r"C:\Users\veermickey\projects\pandas-coder-1.5b\out\adapter"
SYSTEM = ("You are a pandas expert. Given one or more table schemas and a question, "
          "write a single line of pandas code that assigns the answer to a variable "
          "named `result`. Output only the code, no explanation.")
N_ROWS = 12
SEED = 7

# ---------- schema parsing ----------
COL_RE = re.compile(r"([A-Za-z_]\w*)\s*\(([^()]*)\)")
MARK = "Table Name:"

def _scan(inp):
    """Yield (table_name, cols, end_index) handling nested parens."""
    idx = 0
    while True:
        k = inp.find(MARK, idx)
        if k < 0:
            return
        rest = inp[k + len(MARK):]
        m = re.match(r"\s*([A-Za-z_]\w*)\s*", rest)
        if not m:
            idx = k + len(MARK); continue
        p = rest.find("(", m.end())
        if p < 0:
            idx = k + len(MARK); continue
        depth, end = 0, -1
        for i in range(p, len(rest)):
            if rest[i] == "(": depth += 1
            elif rest[i] == ")":
                depth -= 1
                if depth == 0: end = i; break
        if end < 0:
            idx = k + len(MARK); continue
        cols = [(c.lower(), t.strip().lower()) for c, t in COL_RE.findall(rest[p + 1:end])]
        abs_end = k + len(MARK) + end + 1
        yield m.group(1), cols, abs_end
        idx = abs_end

def parse_schema(inp):
    """Return [(table_name, [(col_lower, dtype), ...]), ...]."""
    return [(n, cols) for n, cols, _ in _scan(inp) if cols]

def question_of(inp):
    """Natural-language question = text after the last schema block."""
    last = 0
    for _, _, e in _scan(inp):
        last = e
    return inp[last:].strip()

# ---------- data synthesis ----------
def literals(code):
    strs = re.findall(r'"([^"]*)"', code) + re.findall(r"'([^']*)'", code)
    nums = [float(x) for x in re.findall(r"(?<![\w.])(-?\d+\.?\d*)(?![\w.])", code)]
    return [s for s in strs if s], nums

def numeric_cols(code):
    """Columns the gold query treats numerically (so we can type them to match)."""
    s = set()
    for m in re.finditer(r"\['([^']+)'\]\s*(?:>=|<=|>|<|==|!=)\s*(-?\d+\.?\d*)(?!['\"\w])", code):
        s.add(m.group(1).lower())
    for m in re.finditer(r"\['([^']+)'\]\s*\.\s*(?:sum|mean|max|min|median|std|astype|cumsum|prod|quantile)\b", code):
        s.add(m.group(1).lower())
    return s

def make_df(cols, strlits, numlits, numset, rng):
    data = {}
    n = N_ROWS
    for col, dtype in cols:
        is_num = ("int" in dtype or "float" in dtype or col in numset)
        is_float = "float" in dtype
        if is_num:
            base = (rng.integers(0, 100, n).astype(float) if is_float
                    else rng.integers(0, 100, n))
            vals = list(base)
            for i, v in enumerate(numlits[:n]):
                vals[i] = (float(v) if is_float else int(v))
            data[col] = vals
        else:  # string / categorical
            base = [f"{col}_{rng.integers(0,1000)}" for _ in range(n)]
            for i, s in enumerate(strlits[:n]):
                base[i] = s
            data[col] = base
    return pd.DataFrame(data)

def build_env(tables, gold_code):
    """One fixed environment per item, derived from the GOLD query."""
    strlits, numlits = literals(gold_code)
    numset = numeric_cols(gold_code)
    rng = np.random.default_rng(SEED)
    env = {}
    for name, cols in tables:
        env[name] = make_df(cols, strlits, numlits, numset, rng)
    return env

# ---------- sandboxed execution ----------
SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
                 for k in ["len", "range", "min", "max", "sum", "sorted", "abs", "round",
                           "list", "dict", "set", "tuple", "str", "int", "float", "bool",
                           "True", "False", "None", "enumerate", "zip", "map", "filter"]
                 if (k in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, k))}

UNSAFE = ("import", "__import__", "__builtins__", "__class__", "__subclass", "__globals__",
          "__base__", "__mro__", "getattr", "setattr", "delattr", "globals(", "locals(",
          "vars(", "open(", "exec(", "eval(", "compile(", "input(", "os.", "sys.",
          "subprocess", "shutil", "socket", "pathlib", "Path(", "breakpoint", "__dict__")

def exec_in(env, code):
    """Exec code against a fresh copy of env; return the `result` object or raise."""
    if any(tok in code for tok in UNSAFE):
        raise ValueError("unsafe")
    ast.parse(code)  # syntax gate
    g = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np}
    g.update({k: v.copy() for k, v in env.items()})
    loc = {}
    exec(code, g, loc)  # noqa: S102 - locked-down namespace
    ns = {**g, **loc}
    if "result" in loc:
        return loc["result"]
    tgt = None
    for line in code.splitlines():
        m = re.match(r"\s*([A-Za-z_]\w*)\s*=", line)
        if m:
            tgt = m.group(1)
    if tgt and tgt in ns and tgt not in ("pd", "np"):
        return ns[tgt]
    raise KeyError("no result variable")

def canon(obj):
    """Canonical comparable form: sorted list of stringified cell values."""
    if isinstance(obj, pd.DataFrame):
        vals = obj.values.flatten().tolist()
    elif isinstance(obj, pd.Series):
        vals = obj.tolist()
    elif isinstance(obj, (np.ndarray, list, tuple)):
        vals = list(np.array(obj).flatten().tolist())
    else:
        vals = [obj]
    out = []
    for v in vals:
        if isinstance(v, float) and v.is_integer(): v = int(v)
        out.append(str(v).strip())
    return sorted(out)

def nonempty(obj):
    if isinstance(obj, (pd.DataFrame, pd.Series)): return len(obj) > 0
    if isinstance(obj, (np.ndarray, list, tuple)): return len(obj) > 0
    return obj is not None and not (isinstance(obj, float) and np.isnan(obj))

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--adapter", default=ADAPTER_DEFAULT)
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()

    data = json.load(open(TESTJSON, encoding="utf-8"))
    random.Random(SEED).shuffle(data)
    data = data[: args.n]
    print(f"loaded {len(data)} benchmark questions")

    if args.sanity:
        preds = [ex["query"] for ex in data]
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
        tok = AutoTokenizer.from_pretrained(BASE)
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
        if not args.base:
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        preds = []
        for i, ex in enumerate(data):
            tables = parse_schema(ex["input"])
            schema_txt = "\n".join(f"{n}({', '.join(c for c,_ in cols)})" for n, cols in tables)
            user = f"Schema:\n{schema_txt}\n\nQuestion: {question_of(ex['input'])}"
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=128, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
            preds.append(clean_code(tok.decode(g[0][in_len:], skip_special_tokens=True)))
            if (i + 1) % 50 == 0:
                print(f"  generated {i+1}/{len(data)}")

    match = gold_ok = 0
    fails = []
    for ex, pred in zip(data, preds):
        tables = parse_schema(ex["input"])
        if not tables:
            continue
        try:
            env = build_env(tables, ex["query"])
            gold_val = exec_in(env, ex["query"])
            if not nonempty(gold_val):
                continue
            gold_c = canon(gold_val)
            gold_ok += 1
        except Exception:
            continue  # broken gold -> excluded
        try:
            pred_val = exec_in(env, pred)
            if canon(pred_val) == gold_c:
                match += 1
            else:
                fails.append(question_of(ex["input"])[:70])
        except Exception:
            fails.append("[ERR] " + question_of(ex["input"])[:62])

    tag = "SANITY gold-as-pred" if args.sanity else ("BASE" if args.base else "FINE-TUNED")
    print(f"\n=== {tag} ===")
    print(f"scored set (gold runs & non-empty): {gold_ok}/{len(data)}")
    print(f"execution accuracy: {match}/{gold_ok} = {100*match/max(gold_ok,1):.1f}%")
    if not args.sanity:
        print("sample misses:")
        for f in fails[:12]:
            print("  ", f)


def clean_code(text):
    t = text.strip()
    if "```" in t:
        m = re.search(r"```(?:python)?\s*(.*?)```", t, re.S)
        if m: t = m.group(1).strip()
    # keep only lines that look like code; drop prose
    lines = [ln for ln in t.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


if __name__ == "__main__":
    main()
