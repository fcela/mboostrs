"""Download the 51 TabArena-v0.1 tasks (data and official splits) from OpenML.

    python benches/tabarena/download.py

tasks.json lists each task's OpenML task id, dataset id, target, parquet URL and
split-file URL (built from TabArena-v0.1_tasks_metadata.csv in the TabArena
repository, github.com/autogluon/tabarena). Writes data/<task_id>.parquet and
data/<task_id>_splits.arff; data/ is not tracked.
"""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def fetch(task):
    for url, path in ((task["parquet_url"], DATA / f"{task['task_id']}.parquet"),
                      (task["splits_url"], DATA / f"{task['task_id']}_splits.arff")):
        if not path.exists():
            urllib.request.urlretrieve(url, path)
    return task["task_id"]


def main():
    DATA.mkdir(exist_ok=True)
    tasks = json.loads((HERE / "tasks.json").read_text())
    with ThreadPoolExecutor(6) as pool:
        done = list(pool.map(fetch, tasks))
    print(f"{len(done)} tasks in {DATA}")


if __name__ == "__main__":
    main()
