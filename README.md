# AIE683 HW4 — Air-quality alert service

The assignment files are in `hw4-air-quality-service/`. Do not edit `feed.py`.

## Setup

Python 3.12 and the libraries live in `.venv` at this folder.

```bash
uv sync
```

Open `hw4-air-quality-service/hw4_starter.ipynb` and choose the `.venv` kernel (HW4).

After you have logged runs, browse them from the homework folder:

```bash
cd hw4-air-quality-service
uv run --project .. mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Run on Google Colab

This Mac does not have the Google Cloud CLI. Google Colab is the hosted notebook that can run the same file and hand the results back.

1. Open https://colab.research.google.com and upload `hw4-air-quality-service/hw4_starter.ipynb` (**File → Upload notebook**).
2. Choose **Runtime → Run all**.
3. When the second cell asks, upload `feed.py` and `hw4_submission.py` from that same folder.
4. The last cell downloads `hw4_cloud_outputs.zip`. It contains `answers.json`, `registry.json`, `mlflow_runs.csv`, `mlflow.db`, and the `mlruns` logs. Put that zip back in `hw4-air-quality-service/` and unzip it there if you want those files on this machine.
