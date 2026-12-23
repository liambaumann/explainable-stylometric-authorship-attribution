# shared code for every section (occlusion (=removal+keep), signatures, matching)

import json
import os
import subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

# keep hugging face and triton caches in the repo
# must run before transformers is imported,so in __init__
os.environ.setdefault("HF_HOME", os.path.join(REPO_ROOT, "models"))
os.environ.setdefault("TRITON_HOME", os.path.join(REPO_ROOT, "cache"))


# every run writes to results/<step>/<run-name>/

def run_path(step, name):
    return os.path.join(RESULTS_DIR, step, name)


def check_new_run(step, name, overwrite=False):
    # call before the slow part, so a taken name fails at once
    path = run_path(step, name)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists, pick another run name or pass --overwrite")
    return path


def write_settings(path, settings):
    try:
        command = ["git", "describe", "--always", "--dirty"]
        git = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
        git_commit = git.stdout.strip()
    except OSError:
        # no git installed
        git_commit = ""
    settings = {**settings, "git_commit": git_commit}
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)


def read_settings(step, name):
    path = os.path.join(run_path(step, name), "settings.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no run {name!r} in results/{step}/")
    with open(path) as f:
        return json.load(f)
