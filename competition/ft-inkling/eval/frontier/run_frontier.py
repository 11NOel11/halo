"""Frontier comparison (see PREREG.md). One reply per item per model via OpenRouter; resumable; prints spend.
Run from this folder: python3 -I run_frontier.py <model> [<model> ...]"""
import json, os, random, sys, concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from score_evidence import reward
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.abspath(os.path.join(HERE, "../.."))
items = {x["id"]: x for x in map(json.loads, open(os.path.join(FT, "data/eval_bake.jsonl"))) }
db = sorted(i for i, x in items.items() if x["kind"] == "db" and i.replace("-db-", "-none-") in items)
pick = random.Random(0).sample(db, 100)
ids = pick + [i.replace("-db-", "-none-") for i in pick]
json.dump(ids, open(os.path.join(HERE, "subset_ids.json"), "w"))
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], timeout=1800)
CAP = 45.0

def run(model):
    path = os.path.join(HERE, "out_" + model.replace("/", "_").replace("~", "") + ".jsonl")
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    out = open(path, "a")
    def one(i):
        x = items[i]
        for _ in range(3):
            try:
                r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": x["prompt"]}],
                    max_tokens=12000, temperature=1.0, extra_body={"usage": {"include": True}})
                c = r.choices[0]
                text = c.message.content or ""
                return {"id": i, "kind": x["kind"], "model": model, "text": text, "finish": c.finish_reason,
                        "tokens": r.usage.completion_tokens, "cost": getattr(r.usage, "cost", 0) or 0,
                        "reward": reward(text, c.finish_reason == "stop", x["answer"])}
            except Exception as e:
                err = repr(e)[:200]
        return {"id": i, "kind": x["kind"], "model": model, "error": err, "reward": None, "cost": 0}
    spend = 0.0
    with cf.ThreadPoolExecutor(4) as ex:
        for row in ex.map(one, [i for i in ids if i not in done]):
            if row.get("reward") is None:
                print("ERR", row["id"], row.get("error"), flush=True); continue
            out.write(json.dumps(row) + "\n"); out.flush(); spend += row["cost"]
            if spend > CAP / 5:
                print("per-model cap hit", model, spend, flush=True); break
    rows = [json.loads(l) for l in open(path)]
    for k in ("db", "none"):
        rr = [r["reward"] == 1.0 for r in rows if r["kind"] == k]
        print(model, k, f"{sum(rr)}/{len(rr)}", flush=True)
    print(model, "spend this call $%.2f" % spend, flush=True)

for m in sys.argv[1:]:
    run(m)
