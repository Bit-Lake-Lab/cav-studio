#!/usr/bin/env python3
"""Runs on a control with agents of unequal size, one after the other, and
what each round did with each member.

    scripts/fedlab.py up   --data FILE.txt     # control, four agents in Docker, a dataset
    scripts/fedlab.py run NAME [--members agent-1,agent-2] [--template char-lm]
                               [--set recipe.key=value …]
    scripts/fedlab.py dataset NAME --data FILE.txt [--upto 0.9] [--chunk 2048]
    scripts/fedlab.py score NAME --text FILE.txt [--from 0.9]
    scripts/fedlab.py table                    # the runs so far, one line each
    scripts/fedlab.py down

`up` builds and starts the control of this checkout on the host (port
CAV_STUDIO_LAB_PORT, 7830) with its data under CAV_STUDIO_LAB_HOME
(~/.cache/cav-studio-fedlab), and the agents of docker/compose.hetero.yml
(4, 2, 1 and half a CPU) under the compose project CAV_STUDIO_LAB_PROJECT
(cavfedv2-studio). `run` takes the template's balanced recipe, applies the
`--set` overrides (dotted keys, JSON values), waits for the run and writes
the run and its rounds to CAV_STUDIO_LAB_HOME/results/NAME.json.

A dataset's held-out records are a draw among all of them. To compare a run
with a result published on a fixed split of one text, `dataset` makes a
second dataset from the head of the file (`--upto`), in records of `--chunk`
characters that keep the line breaks, `run --dataset NAME` trains on it, and
`score` asks the trained run for the perplexity of the tail (`--from`) and
adds its natural logarithm, the loss per token, to the run's file.

Needs Docker and cargo; nothing but the standard library.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.expanduser(os.environ.get("CAV_STUDIO_LAB_HOME", "~/.cache/cav-studio-fedlab"))
PORT = int(os.environ.get("CAV_STUDIO_LAB_PORT", "7830"))
PROJECT = os.environ.get("CAV_STUDIO_LAB_PROJECT", "cavfedv2-studio")
BASE = f"http://127.0.0.1:{PORT}"
COMPOSE = ["docker", "compose", "-p", PROJECT, "-f", os.path.join(ROOT, "docker", "compose.hetero.yml")]
AGENTS = ["agent-1", "agent-2", "agent-3", "agent-4"]
STATE = os.path.join(HOME, "state.json")


def api(method, path, body=None, timeout=120):
    token = open(os.path.join(HOME, "control", "admin.token")).read().strip()
    req = urllib.request.Request(BASE + path, method=method, headers={"Authorization": f"Bearer {token}"})
    if body is not None:
        req.data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path}: {e.code} {e.read().decode()[:500]}")


def answers():
    try:
        urllib.request.urlopen(BASE + "/v1/status", timeout=2)
        return True
    except OSError:
        return False


def wait(what, secs, f):
    start = time.time()
    while True:
        v = f()
        if v:
            return v
        if time.time() - start > secs:
            raise SystemExit(f"timed out waiting for {what}")
        time.sleep(0.5)


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save(s):
    json.dump(s, open(STATE, "w"), indent=1)


def up(a):
    os.makedirs(os.path.join(HOME, "results"), exist_ok=True)
    target = os.environ.get("CARGO_TARGET_DIR", os.path.join(ROOT, "rust", "target"))
    binary = os.path.join(target, "release", "cav-studio-control")
    if not answers():
        subprocess.run(["cargo", "build", "--release", "-p", "cav-studio-control"], cwd=os.path.join(ROOT, "rust"),
                       check=True)
        log = open(os.path.join(HOME, "control.log"), "a")
        p = subprocess.Popen([binary, "--data-dir", os.path.join(HOME, "control"), "--listen", f"0.0.0.0:{PORT}",
                              "--advertise", f"http://host.docker.internal:{PORT}"], stdout=log, stderr=log,
                             start_new_session=True)
        open(os.path.join(HOME, "control.pid"), "w").write(str(p.pid))
        wait("the control", 30, answers)
    s = state()
    nodes = {n["name"]: n for n in api("GET", "/v1/nodes?limit=100")["items"]}
    if not all(x in nodes for x in AGENTS):
        env = dict(os.environ, CAV_STUDIO_SERVER=f"http://host.docker.internal:{PORT}")
        for i, name in enumerate(AGENTS, 1):
            if name not in nodes:
                env[f"CAV_STUDIO_CODE_{i}"] = api("POST", "/v1/enroll-codes", {"labels": ["fedlab"]})["enroll"]["code"]
        subprocess.run(COMPOSE + ["up", "-d", "--build"], env=env, check=True)
    else:
        subprocess.run(COMPOSE + ["up", "-d"], check=True)

    def online():
        items = api("GET", "/v1/nodes?state=online,busy&limit=100")["items"]
        by = {n["name"]: n for n in items}
        return by if all(x in by for x in AGENTS) else None

    nodes = wait("four online nodes", 600, online)
    s["nodes"] = {name: nodes[name]["id"] for name in AGENTS}
    for name in AGENTS:
        n = nodes[name]
        cal = n.get("calibration") or {}
        print(f"  {name}  {n['id']}  cpus={n['hardware'].get('cpus')}  gflops={cal.get('cpu_gflops')}")
    if a.data and "dataset_version" not in s:
        ds = api("POST", "/v1/datasets", {"name": os.path.basename(a.data), "kind": "text",
                                          "source": {"type": "path", "path": os.path.abspath(a.data),
                                                     "split": a.split}}, timeout=600)
        s["dataset_version"] = ds["first"]["id"]
        print("  dataset", ds["first"]["id"], json.dumps(ds["first"]["stats"]))
    save(s)


def dataset(a):
    s = state()
    text = open(a.data, encoding="utf-8").read()
    text = text[: int(len(text) * a.upto)]
    d = os.path.join(HOME, "datasets", a.name)
    os.makedirs(d, exist_ok=True)
    for i in range(0, len(text), a.chunk):
        open(os.path.join(d, f"{i // a.chunk:06d}.txt"), "w", encoding="utf-8").write(text[i:i + a.chunk])
    ds = api("POST", "/v1/datasets", {"name": a.name, "kind": "text",
                                      "source": {"type": "path", "path": d, "split": "document"}}, timeout=600)
    s.setdefault("datasets", {})[a.name] = ds["first"]["id"]
    save(s)
    print("  dataset", a.name, ds["first"]["id"], json.dumps(ds["first"]["stats"]))


def score(a):
    out = os.path.join(HOME, "results", a.name + ".json")
    x = json.load(open(out))
    text = open(a.text, encoding="utf-8").read()
    text = text[int(len(text) * getattr(a, "from")):]
    nll, tokens = 0.0, 0
    for i in range(0, len(text), a.piece):
        r = api("POST", f"/v1/runs/{x['run']['id']}/infer",
                {"round": None, "op": "perplexity", "text": text[i:i + a.piece]}, timeout=1800)
        nll += math.log(r["value"]) * r["tokens"]
        tokens += r["tokens"]
    x["scored"] = {"text": os.path.basename(a.text), "from": getattr(a, "from"), "tokens": tokens,
                   "loss": nll / tokens}
    json.dump(x, open(out, "w"), indent=1)
    print(f"  {a.name}: loss {nll / tokens:.4f} on {tokens} tokens of {os.path.basename(a.text)}")


def set_path(obj, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        obj = obj.setdefault(k, {})
    obj[keys[-1]] = value


def run(a):
    s = state()
    out = os.path.join(HOME, "results", a.name + ".json")
    if os.path.exists(out) and not a.force:
        print(f"skip {a.name}: done")
        return
    template = api("GET", f"/v1/templates/{a.template}")
    recipe = template["presets"]["balanced"]
    version = s["datasets"][a.dataset] if a.dataset else s["dataset_version"]
    body = {"name": a.name, "dataset_version": version,
            "architecture": {"type": "template", "id": a.template}, "recipe": recipe,
            "nodes": {"ids": [s["nodes"][m] for m in a.members.split(",")]}}
    for kv in a.set:
        k, v = kv.split("=", 1)
        set_path(body, k, json.loads(v))
    created = api("POST", "/v1/runs", body, timeout=600)
    rid = created["id"]
    print(f"  run {rid}: {created.get('params')} params, vocab {created.get('vocab_size')}, "
          f"{recipe['rounds']} rounds × {recipe['inner_steps']} steps, global batch {recipe['global_batch']}",
          flush=True)
    last = -1
    t0 = time.time()
    while True:
        r = api("GET", f"/v1/runs/{rid}")
        if r["round"] != last:
            last = r["round"]
            e = r.get("last_eval") or {}
            print(f"  round {last:3d}  holdout {e.get('holdout_loss')}  {time.time() - t0:6.0f} s", flush=True)
        if r["state"] not in ("queued", "running"):
            break
        time.sleep(2)
    rounds = api("GET", f"/v1/runs/{rid}/rounds?sort=round&limit=500")["items"]
    names = {v: k for k, v in s["nodes"].items()}
    for rd in rounds:
        for m in rd["members"]:
            m["name"] = names.get(m["node_id"], m["node_id"])
    json.dump({"name": a.name, "run": r, "rounds": rounds, "wall_secs": time.time() - t0, "request": body},
              open(out, "w"), indent=1)
    print(f"  {a.name}: {r['state']}  best {(r.get('best') or {}).get('holdout_loss')}  "
          f"last {(r.get('last_eval') or {}).get('holdout_loss')}  {r.get('error') or ''}")
    if r["state"] != "completed":
        raise SystemExit(1)


def table(_a):
    d = os.path.join(HOME, "results")
    print("| run | members | rounds | best holdout loss | last | scored text | wall s | weights (last round) | "
          "max drift, first → last |")
    print("|---|---|---:|---:|---:|---:|---:|---|---|")
    for f in sorted(os.listdir(d)):
        x = json.load(open(os.path.join(d, f)))
        r, rounds = x["run"], x["rounds"]
        if not rounds:
            continue
        w = " / ".join(f"{m['name'][-1]}:{m['weight']:.2f}" for m in rounds[-1]["members"] if m.get("weight") is not None)
        drift = [max([m["drift"] for m in rd["members"] if m.get("drift") is not None] or [0.0]) for rd in rounds]
        best = (r.get("best") or {}).get("holdout_loss")
        last = (r.get("last_eval") or {}).get("holdout_loss")
        scored = f"{x['scored']['loss']:.4f}" if x.get("scored") else "—"
        print(f"| `{x['name']}` | {len(rounds[-1]['members'])} | {len(rounds)} | {best:.4f} | {last:.4f} | {scored} | "
              f"{x['wall_secs']:.0f} | {w} | {drift[0]:.3f} → {drift[-1]:.3f} |")


def down(_a):
    subprocess.run(COMPOSE + ["down", "-v", "--remove-orphans"])
    pid = os.path.join(HOME, "control.pid")
    if os.path.exists(pid):
        try:
            os.kill(int(open(pid).read()), 15)
        except (OSError, ValueError):
            pass
        os.remove(pid)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("up")
    p.add_argument("--data", default="")
    p.add_argument("--split", default="paragraphs")
    p.set_defaults(f=up)
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("--members", default=",".join(AGENTS))
    p.add_argument("--template", default="char-lm")
    p.add_argument("--dataset", default="")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--force", action="store_true")
    p.set_defaults(f=run)
    p = sub.add_parser("dataset")
    p.add_argument("name")
    p.add_argument("--data", required=True)
    p.add_argument("--upto", type=float, default=1.0)
    p.add_argument("--chunk", type=int, default=2048)
    p.set_defaults(f=dataset)
    p = sub.add_parser("score")
    p.add_argument("name")
    p.add_argument("--text", required=True)
    p.add_argument("--from", type=float, default=0.0)
    p.add_argument("--piece", type=int, default=16384)
    p.set_defaults(f=score)
    sub.add_parser("table").set_defaults(f=table)
    sub.add_parser("down").set_defaults(f=down)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    sys.exit(main())
