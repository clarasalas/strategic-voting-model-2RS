# Perceived viability and first-round coordination

An agent-based model of how voters use polls in the first round of a two-round election: when that leads to
coordination, when it is wasted, and when it backfires. Work in progress; no result here is final.

**Project page, with the first results: https://clarasalas.github.io/strategic-voting-model-2RS/**

It follows the frozen model of the master's thesis,
[strategic-voting-thesis-model-2RS](https://github.com/clarasalas/strategic-voting-thesis-model-2RS).

| Folder | What is in it |
|---|---|
| `runoff/` | The model: scenarios, readings of the poll, behaviours, schedules and polls, outcomes |
| `experiments/` | One script per experiment. Each states its question and its decision rules at the top |
| `results/` | Summary tables. Raw runs go to `results/raw/`, which is not committed: they regenerate from seeds |
| `page/` | Builds the project page, `docs/index.html`: run `python page/build.py` after new results |
| `figures/` | One script per paper figure, with its PDF and PNG |
| `tests/` | The rules, and the properties derived in the protocol |

```bash
pip install -e . pytest
python -m pytest
python experiments/config_0_1.py
```

`FIRST_LOOK.md` is an exploratory preview, run before the protocol's own configurations.

## Licence

Code: GPL-3.0-or-later ([`LICENSE`](LICENSE)). Results and figures: CC BY-SA 4.0 ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
