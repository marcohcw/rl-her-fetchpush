"""Keep all Kaggle CPU slots busy with the sessions in automation/queue.txt, and bring finished results into the repo.

Run once an hour by .github/workflows/kaggle-scheduler.yml (or by hand: `python automation/kaggle_scheduler.py`).
Each run:
  1. checks every session this script launched that is not yet collected;
  2. for each one that has finished (or failed): downloads its output, unpacks results/ and logs/ into
     results/corrado2024/ (logs go to logs_<SESSION>/), and marks it collected in automation/state.json;
  3. counts how many of your Kaggle notebooks are running or queued right now (including ones you started by hand);
  4. launches the next sessions from the queue until MAX_SLOTS are busy.

Needs the Kaggle command-line tool (`pip install kaggle`), KAGGLE_USERNAME and KAGGLE_API_TOKEN (or the older KAGGLE_KEY) in the environment.
`--dry-run` prints what it would do without launching or downloading anything.
"""
import argparse, csv, io, json, os, re, shutil, subprocess, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUTO = ROOT / "automation"
WORK = AUTO / "_work"
NOTEBOOK = ROOT / "kaggle_corrado2024.ipynb"
RESULTS = ROOT / "results" / "corrado2024"
MAX_SLOTS = 5                       # Kaggle runs at most 5 CPU notebooks at once per account
ACTIVE = ("running", "queued", "new")
DONE = ("complete", "error", "cancel")
KEEP = {"evaluations.npz", "config.yml", "args.yml", "monitor.csv", "progress.csv"}  # files kept per run


def sh(args, check=True):
    p = subprocess.run(args, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed ({p.returncode}): {p.stdout[-500:]} {p.stderr[-500:]}")
    return p.stdout


def status(ref):
    """'running', 'queued', 'complete', 'error', 'cancel' or 'unknown' (the CLI prints e.g. ... has status "KernelWorkerStatus.COMPLETE")."""
    try:
        out = sh(["kaggle", "kernels", "status", ref]).lower()
    except RuntimeError as e:
        print(f"  status of {ref} unavailable: {e}")
        return "unknown"
    for s in ACTIVE + DONE:
        if s in out:
            return s
    return "unknown"


def slug(session):
    return f"corrado-{session.lower()}"


def busy_slots(user):
    """Your notebooks that are running or queued now, including ones started by hand in the browser."""
    out = sh(["kaggle", "kernels", "list", "--mine", "--page-size", "100", "--csv"])
    rows = list(csv.DictReader(io.StringIO(out)))
    now = datetime.now(timezone.utc)
    busy = []
    for r in rows:
        ref = r.get("ref", "").strip()
        if not ref:
            continue
        t = r.get("lastRunTime", "")
        try:   # only notebooks run in the last 13 h can still be running (Kaggle stops runs at 12 h)
            ts = datetime.fromisoformat(t.replace("Z", "+00:00").replace(" ", "T"))
            ts = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
            if (now - ts).total_seconds() > 13 * 3600:
                continue
        except ValueError:
            pass
        if status(ref) in ACTIVE:
            busy.append(ref)
    return busy


def collect(user, session, state, dry):
    ref = f"{user}/{slug(session)}"
    out = WORK / session
    print(f"  collecting {session} from {ref}")
    if dry:
        return
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    sh(["kaggle", "kernels", "output", ref, "-p", str(out)])
    zips = list(out.rglob(f"corrado_{session}.zip"))
    n_runs = 0
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            for name in z.namelist():
                parts = Path(name).parts
                if ".." in parts or name.startswith("/"):
                    continue
                if parts[0] == "results" and Path(name).name in KEEP:
                    dest = RESULTS / Path(*parts[1:])
                elif parts[0] == "logs" and name.endswith(".log"):
                    dest = RESULTS / f"logs_{session}" / Path(*parts[1:])
                else:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(name))
                n_runs += name.endswith("evaluations.npz")
    for png in out.rglob(f"corrado_{session}.png"):
        (RESULTS / "session_plots").mkdir(parents=True, exist_ok=True)
        shutil.copy(png, RESULTS / "session_plots" / png.name)
    state["launched"][session]["collected"] = datetime.now(timezone.utc).isoformat(timespec="minutes")
    state["launched"][session]["runs_with_results"] = n_runs
    print(f"    {n_runs} runs with results" + ("" if zips else " (no zip found in the output)"))


def launch(user, session, dry):
    d = WORK / f"push_{session}"
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    nb = json.loads(NOTEBOOK.read_text())
    src = "".join(nb["cells"][1]["source"])
    if not re.search(r'SESSION = "R\d+"', src):
        raise RuntimeError("could not find the SESSION line in the notebook")
    nb["cells"][1]["source"] = re.sub(r'SESSION = "R\d+"', f'SESSION = "{session}"', src).splitlines(keepends=True)
    (d / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {"id": f"{user}/{slug(session)}", "title": slug(session), "code_file": "notebook.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"  launching {session} as {meta['id']}")
    if not dry:
        print("   ", sh(["kaggle", "kernels", "push", "-p", str(d)]).strip()[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    user = os.environ.get("KAGGLE_USERNAME")
    if not user or not (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")):
        print("KAGGLE_USERNAME and KAGGLE_API_TOKEN are not set: add them as GitHub repository secrets (see automation/README.md).")
        return 0
    state_f = AUTO / "state.json"
    state = json.loads(state_f.read_text())
    queue = [l.strip() for l in (AUTO / "queue.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    WORK.mkdir(parents=True, exist_ok=True)

    print("1) sessions launched earlier")
    for session, info in state["launched"].items():
        if info.get("collected"):
            continue
        st = status(f"{user}/{slug(session)}")
        info["last_status"] = st
        print(f"  {session}: {st}")
        if st in DONE:
            try:
                collect(user, session, state, a.dry_run)
            except RuntimeError as e:
                print(f"    could not collect {session} yet: {e}")

    print("2) free slots")
    busy = busy_slots(user)
    free = MAX_SLOTS - len(busy)
    print(f"  busy: {len(busy)} {busy}; free: {free}")

    print("3) launching")
    todo = [s for s in queue if s not in state["launched"]]
    for session in todo[:max(free, 0)]:
        try:
            launch(user, session, a.dry_run)
            state["launched"][session] = {"launched": datetime.now(timezone.utc).isoformat(timespec="minutes")}
        except RuntimeError as e:
            print(f"    launch of {session} failed: {e}")
            break
    left = [s for s in queue if s not in state["launched"]]
    print(f"  queue left: {len(left)} sessions" + (f" (next {left[0]})" if left else ""))
    if not left and all(v.get("collected") for v in state["launched"].values()):
        print("ALL DONE: queue empty and every session collected")
    if not a.dry_run:
        state_f.write_text(json.dumps(state, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
