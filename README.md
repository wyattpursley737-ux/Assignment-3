# PoleMaster (DQN for CartPole-v1)

This project trains a Deep Q Network (DQN) agent to solve the Gymnasium CartPole-v1 environment.

## Folder layout

- src/ : Python source code
- runs/ : outputs created at runtime (metrics, plots, logs, eval montage)
- report/ : APA report output (DOCX)

## Requirements

- Python 3.10 or 3.11 recommended
- Windows, macOS, or Linux

## Setup (Windows Command Prompt)

From the project root:

1) Create and activate a virtual environment
   - python -m venv .venv
   - .venv\Scripts\activate

2) Install dependencies
   - pip install -r requirements.txt

## Train the agent

- python -m src.train

When training completes, the console prints the run directory, for example:
runs/run_YYYYMMDD_HHMMSS

Artifacts are saved under that run directory:
- train_metrics.csv
- plots/training_return.png
- plots/epsilon.png
- plots/loss.png
- logs/run_log.txt

## Generate the APA report (DOCX)

After you have a run directory:

- python -m src.report_generator --run_dir runs/run_YYYYMMDD_HHMMSS --out report/PoleMaster_APA_Report.docx --format docx

A Markdown version is also available:
- python -m src.report_generator --run_dir runs/run_YYYYMMDD_HHMMSS --out report/report_apa.md --format md

## Optional menu app

- python -m src.app

## What to submit

Upload a link (GitHub or cloud storage) that contains:
- src/ (all .py files)
- requirements.txt
- report/PoleMaster_APA_Report.docx (generated after running)
- at least one runs/run_*/ folder (or include screenshots inside the report)

Do not upload your .venv folder.
