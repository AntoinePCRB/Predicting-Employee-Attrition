"""Run one of our experiment scripts on Kaggle's machines (extra CPU/GPU in parallel with the local PC).

How it works
  push : bundles src/*.py + params/*.json + the experiment script into ONE self-contained `run.py`
         (files embedded as base64), with a kernel-metadata.json attaching the competition data, and pushes it
         as a PRIVATE Kaggle notebook. On Kaggle, run.py rebuilds the project tree in /kaggle/working, copies the
         competition CSVs into data/ (folds.csv is regenerated deterministically: same seed -> same folds),
         optionally pip-installs extra packages, then runs the experiment. Outputs land in /kaggle/working/{oof,preds,submissions}.
  status: shows the kernel's state (queued / running / complete / error).
  pull : downloads the kernel's outputs and copies oof/ preds/ submissions/ .npy/.csv into the local project,
         plus the run log into logs/kaggle_<slug>.log.

Usage (from the repo root):
  .venv/Scripts/python tools/kaggle_run.py push experiments/07_glm_staircase.py --args 0.01 [--gpu] [--pip pytabkit]
  .venv/Scripts/python tools/kaggle_run.py status <slug>
  .venv/Scripts/python tools/kaggle_run.py pull   <slug>
The slug is printed by `push` (derived from the script name + args).
"""
import argparse, base64, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "antoinepcrb"
COMPETITION = "playground-series-s6e12"
KAGGLE = str(ROOT / ".venv" / "Scripts" / "kaggle")
BUILD = ROOT / "build" / "kaggle"

RUNNER = r'''
import base64, glob, os, shutil, subprocess, sys
FILES = __FILES__
ARGS, PIP, SCRIPT = __ARGS__, __PIP__, __SCRIPT__
W = "/kaggle/working"
for rel, b64 in FILES.items():
    p = os.path.join(W, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(base64.b64decode(b64))
os.makedirs(os.path.join(W, "data"), exist_ok=True)
for name in ("train.csv", "test.csv", "sample_submission.csv"):
    hits = [h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if "playground-series-s6e12" in h]
    print("data:", name, "->", hits[0], flush=True)
    shutil.copy(hits[0], os.path.join(W, "data", name))
if PIP:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP], check=True)
print("running:", SCRIPT, ARGS, flush=True)
r = subprocess.run([sys.executable, "-u", os.path.join(W, SCRIPT), *ARGS], cwd=W)
shutil.rmtree(os.path.join(W, "data"), ignore_errors=True)   # don't ship 150 MB of inputs back as outputs
sys.exit(r.returncode)
'''


def slug_for(script, args):
    import hashlib
    s = Path(script).stem + ("-" + "-".join(args) if args else "")
    slug = ("s6e12-" + re.sub(r"[^a-z0-9]+", "-", s.lower())).strip("-")
    if len(slug) > 50:   # Kaggle limit: keep it unique with a short hash of the full name
        slug = slug[:43].rstrip("-") + "-" + hashlib.md5(slug.encode()).hexdigest()[:6]
    return slug


def kaggle(*a):
    r = subprocess.run([KAGGLE, *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = re.sub(r"KGAT_[A-Za-z0-9_]+", "KGAT_***", (r.stdout or "") + (r.stderr or ""))
    return r.returncode, out


def push(script, args, gpu, pip):
    script = Path(script).as_posix()
    files = {p.relative_to(ROOT).as_posix(): p for p in
             [*ROOT.glob("src/*.py"), *ROOT.glob("params/*.json"), ROOT / script]}
    emb = {rel: base64.b64encode(p.read_bytes()).decode() for rel, p in files.items()}
    slug = slug_for(script, args)
    d = BUILD / slug
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    code = (RUNNER.replace("__FILES__", repr(emb)).replace("__ARGS__", repr(list(args)))
            .replace("__PIP__", repr(list(pip))).replace("__SCRIPT__", repr(script)))
    (d / "run.py").write_text(code, encoding="utf-8")
    meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": bool(gpu), "enable_tpu": False,
            "enable_internet": bool(pip), "competition_sources": [COMPETITION],
            "dataset_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"bundle: {d} ({len(files)} files, {(d / 'run.py').stat().st_size / 1e3:.0f} kB), gpu={gpu}, pip={list(pip)}")
    rc, out = kaggle("kernels", "push", "-p", str(d))
    print(out.strip()); print("slug:", slug)
    return rc


def status(slug):
    rc, out = kaggle("kernels", "status", f"{USER}/{slug}")
    print(out.strip()); return rc


def pull(slug):
    with tempfile.TemporaryDirectory() as tmp:
        rc, out = kaggle("kernels", "output", f"{USER}/{slug}", "-p", tmp)
        print("\n".join(l for l in out.splitlines() if "%|" not in l and l.strip())[-500:])
        t = Path(tmp)
        for sub in ("oof", "preds", "submissions"):
            for f in t.rglob(f"{sub}/*"):
                (ROOT / sub).mkdir(exist_ok=True); shutil.copy(f, ROOT / sub / f.name); print("got", f"{sub}/{f.name}")
        for f in t.glob("*.log"):
            (ROOT / "logs").mkdir(exist_ok=True); shutil.copy(f, ROOT / "logs" / f"kaggle_{slug}.log")
            print("log ->", f"logs/kaggle_{slug}.log")
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "pull"])
    ap.add_argument("target", help="experiment script (push) or slug (status/pull)")
    ap.add_argument("--args", nargs="*", default=[])
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--pip", nargs="*", default=[])
    a = ap.parse_args()
    sys.exit({"push": lambda: push(a.target, a.args, a.gpu, a.pip),
              "status": lambda: status(a.target), "pull": lambda: pull(a.target)}[a.cmd]())
