import argparse, orjson, numpy as np, re, json, os
from .pipeline import answer

def norm(s): return re.sub(r"\W+","", s.lower())

def f1(pred, gold):
    ps, gs = norm(pred), norm(gold)
    if not ps and not gs: return 1.0
    if not ps or not gs: return 0.0
    # char-level F1 (simple)
    inter = sum((c in gs) for c in ps)
    if inter==0: return 0.0
    p = inter/len(ps); r = inter/len(gs)
    return 2*p*r/(p+r)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default="data/eval/qa_eval.jsonl")
    ap.add_argument("--runs_dir", default="runs")
    args = ap.parse_args()

    os.makedirs(args.runs_dir, exist_ok=True)
    rows = [orjson.loads(l) for l in open(args.qa,"rb").read().splitlines()]
    scores=[]
    for row in rows:
        res = answer(row["question"])
        pred = res["answer"]
        scores.append({"q": row["question"], "gold": row["answer"], "pred": pred, "f1": f1(pred, row["answer"]),
                       "cites": res["citations"]})

    outp = os.path.join(args.runs_dir, "eval_results.json")
    open(outp,"w",encoding="utf-8").write(json.dumps(scores, indent=2))
    print("Mean F1:", float(np.mean([s["f1"] for s in scores])))
    print("Saved detailed results to", outp)
