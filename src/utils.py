import os, json, orjson, yaml
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()

def cfg(): return yaml.safe_load(open("config.yaml","r"))
def env(k, d=None): return os.getenv(k, d)

def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for r in rows: f.write(orjson.dumps(r) + b"\n")
