# Explainable Stylometric Authorship Attribution
Release Repository for TU Wien Bachelor Thesis "Explainable Stylometric Authorship Attribution"

## Setup
```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data
For the two thesis datasets in `data/raw/`, e.g.:
```
data/raw/reuters/C50train/, C50test/
data/raw/darkreddit/darkreddit_authorship_attribution_{train,val,test}_anon.jsonl
```
Convert them once, from the repo root:
```
python datasets/reuters.py
python datasets/darkreddit.py
```

To add **additional** datasets, either create a new script in `datasets/`, or add them in the following format manually:
```
data/<dataset>/train.jsonl
data/<dataset>/test.jsonl
data/<dataset>/val.jsonl    (optional)
```
One JSON line per text:
```
{"author": "<user1>", "text": "..."}
```
The folder name is the name used with `--dataset`. A text's id is its position among its author's texts in that file, so line order matters.

## The runs in more detail
Every run gets a name and writes its result table (as a CSV) and `settings.json` to `results/<step>/<name>/`.
An existing name is never overwritten unless `--overwrite` option is used.

### Centroids
Example:
```
python -m esaa.centroids --dataset darkreddit --name darkreddit
```
| option | default | note |
|---|---|---|
| `--dataset` | required | `reuters` or `darkreddit` |
| `--name` | required | run name, used by other runs as `--centroids` |
| `--model` | `luar-mud` | |
| `--count` | `50` | train texts per author, or `all` |
| `--overwrite` | off | |

### Removal
Example:
```
python -m removal.run --name darkreddit --centroids darkreddit
```
| option | default | note |
|---|---|---|
| `--name` | required | run name |
| `--centroids` | required | *needs* to match centroids run name, thus sets dataset and model |
| `--total` | `50` | test texts in total, rounded down to split evenly over the authors |
| `--overwrite` | off | |

### Signatures
Example:
```
python -m signatures.run --name darkreddit --dataset darkreddit
```
| option | default | note |
|---|---|---|
| `--name` | required | run name |
| `--dataset` | required | needs a val split |
| `--model` | `luar-mud` | |
| `--count` | `50` | val comments per author, all if an author has fewer |
| `--overwrite` | off | |

