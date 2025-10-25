import requests, json
from .utils import env

def _base():
    prov = env("PROVIDER","openai").lower()
    if prov=="openai": return "https://api.openai.com/v1", env("OPENAI_API_KEY")
    if prov=="groq":   return "https://api.groq.com/openai/v1", env("GROQ_API_KEY")
    if prov=="local":  return env("LOCAL_BASE_URL","http://localhost:1234/v1"), None
    raise ValueError("Bad PROVIDER")

def generate(system, user, model=None, temperature=0.2, max_tokens=600):
    base, key = _base()
    headers={"Content-Type":"application/json"}
    if key: headers["Authorization"] = f"Bearer {key}"
    payload={"model": model or env("LLM_MODEL","gpt-4o-mini"),
             "messages":[{"role":"system","content":system},{"role":"user","content":user}],
             "temperature": temperature, "max_tokens": max_tokens}
    r=requests.post(f"{base}/chat/completions", headers=headers, data=json.dumps(payload), timeout=90)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
