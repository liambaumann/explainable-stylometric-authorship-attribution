# shared code for every section (removal, keep, signatures, matching)

import json
import os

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
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)


def read_settings(step, name):
    path = os.path.join(run_path(step, name), "settings.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no run {name!r} in results/{step}/")
    with open(path) as f:
        return json.load(f)
