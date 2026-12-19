An IT Hackathon project focused on solving the 2D irregular nesting problem using efficient optimization algorithms to maximize material utilization and minimize waste.

## Prerequisites

- **Python** 3.10+
- **Dependencies:** `numpy`, `shapely`

## Installation

1. Clone the repository
2. Create and activate a virtual environment:
Windows (PowerShell):
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```
3. Install the required libraries:
```bash
pip install numpy shapely
```

## Usage
### Run a Single Test Case
The following command runs test case set_000000.json from the train directory and saves the ouput as set_000000_ouput.json.
```bash
python 2dnesting.py train\set_000000.json set_000000_output.json --time 100
```
Note: If python is not recognized, try using py instead.

### Run with Benchmark Runner
The following command runs 12 test cases from the train dataset, with a time limit of 110 seconds per test case.
To evaluate the solver across a dataset with a fixed time limit:
```bash
python runner.py --solver 2dnesting.py --dataset train --limit 12 --time-limit 110
```
### Project Files:
- 2dnesting.py – Main solver for 2D irregular nesting optimization.
- runner.py – Runs and evaluates multiple test cases in parallel.
