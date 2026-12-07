# Certified Truthful Generalization — submission artifact

Anonymous artifact for a double-blind submission: the code and the derived tables behind every
number in the paper.

## Reproduce

    make fetch    # public inputs from their own distributors, each checked by sha256 or commit
    make check    # tests, the pre-registration freeze, the tables and the paper macros
    make derive   # regenerate the derived artifacts and paper/derived/*.tex from runs/rtg/

Requires Python 3.10+ with `requirements.txt`, plus git, curl, unzip and sha256sum. Expected:
`make check` ends with `check: all passed` (430 tests pass, 14 skip), and `make derive` leaves
`paper/derived/` unchanged. Set `PY=` to choose the interpreter.

`make fetch` downloads TAB and SPIA (git, pinned commits), UCI Adult, DB-Bio (Hugging Face, pinned
revision), ICD-10-CM FY2026 and ISCO-08. Two tests need GeoNames `cities1000.txt` and
`admin1CodesASCII.txt` in `data/geo/raw/`; GeoNames changes daily and cannot be pinned, so these
tests skip when the files are absent. The UN M49 table is shipped as `data/geo/raw/m49_en.csv`.

## Layout

    rtg/                 library: lattices, the linear program, baselines, certificate, text pipeline, tests
    experiments/         one script per artifact; `make heavy-help` lists the GPU / long-CPU runs
    experiments/lattices/  frozen generalization lattices and priors
    verification/        independent re-checks of the certificate's coverage and the LP's optimality
    runs/rtg/            derived artifacts every number is read from
    paper/derived/       tables and macros generated from runs/rtg/ (no number is typed into the paper)

## Not included

The rewritten documents and the raw adversary answers are withheld: they are derived from court
judgments about real people. `runs/rtg/render/r1-build/gate_control.jsonl` and
`runs/rtg/e1/truth_audit.r1-pool.json` are redacted, keeping only the fields the paper reads. Three
scripts read the withheld files (`pool_shift.py`, `variant_fairness.py`, `paper_teaser.py`); their
outputs are shipped and they are left out of `make check` / `make derive`.

## Anonymization

`runs/rtg/prereg.json` signs its own contents. Two fields were edited for anonymity: a model path
became the bare model name, and a reference to related work by the authors was made generic. The
file was then re-signed. No registered quantity changed.
