# Checkpoint-based research archive

- [Fixed-A communication experiments](crowdgpt-comm-experiments/REPORT.md) and their [3B projection](crowdgpt-comm-experiments/3B_PROJECTION.md)
- [12M continuation experiments and handoff](n2n_vs_relora/PLAN.md), including projection variants, client counts, synchronous scaling and gradient-noise probes
- [Proposal v1](mechuchuchu_proposal_v1.pdf) for adapting a pretrained 3B model

The 12M continuation experiments use checkpoints from the [12M from-scratch run](../../LONG12.md). Reproduce the archived runs from their own directories. The communication suite sets up its shared Python imports in its shell runners. For the individual 12M scripts, start in `n2n_vs_relora/archive/checkpoint-based/n2n_vs_relora` and set the shared module path before following the commands in each report.

```bash
export PYTHONPATH="$PWD/../../..${PYTHONPATH:+:$PYTHONPATH}"
```

Place the pinned `data.parquet`, generated `train.bin` and `val.bin`, and the required `long12-*.pt` checkpoints in the working directory. Run `python more12.py` there to generate the continuation stream using the shared tokenizer.

The [current 12M from-scratch study](../../PRETRAIN12.md) and [3B pretraining proposal](../../../proposal/mechuchuchu_proposal_v2.md) are linked from the repository root.
