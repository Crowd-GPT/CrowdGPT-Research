# Results index

Start with the [analysis report](REPORT.md). All paths are relative to this directory. The report bundle includes text results, Markdown and figures. It excludes models, optimizer states, token arrays, tokenizer assets and checkpoints.

| Report section | Evidence | Interpretation |
|---|---|---|
| 1–2 | [Initial comparison](results.txt), [scaling runs](scale.txt), [aggregate](summary.txt), [learning rate](lr.txt), [plot](scale.png) | Three seeds. The LR override is 0.004. |
| 3 | [Checkpoint timings](wall.txt), [1 and 10 Gbps](wall_summary.txt), [2 Gbps](low.txt), [plot](wall.png) | Serial times measured, parallel times projected. The 64M calculation appears directly in the report. |
| 4 | [Codec runs](wire.txt), [mixed precision subset](mixed.txt) | The mixed rows are already in wire.txt. Count them once. |
| 5 | [Departure](exit.txt), [variable shares](varying.txt), [method](exit_readme.md) | Both logs use the header in exit.txt. |
| 6–7 | [Main runs](lag.txt), [additional policies](extra.txt), [allocation](alloc.txt), [budget](budget.txt), [plot](comm.png), [method](lag_readme.md) | Raw curves have eight CE measurements. In budget.txt k=0 means dense, k=4 means 25% retained and k=8 means 50%. |
| 8 | [Deterministic replay](assign.txt), [online policies](online.txt) | Synthetic timings. The wins column counts strict wins against EMA. |
| Setup | [Original setup and commands](README.md) | Reproduction requires the experiment scripts and input data separately. |

## Reading the logs

- Text tables use whitespace separators. In timing files, nan means the target was not observed within the available training budget.
- Worker CE measures the decoded worker snapshot. Master CE measures the server model. The report uses worker CE when both are available.
- The scripts live under CrowdGPT/experiments/v2 in the source workspace. The online replay uses edu_online.py. The other command sequences appear in the linked notes.
- Rebuild the budget summary from the raw curves with the following command from the bench directory.

```bash
python ../CrowdGPT/experiments/v2/edu_budget.py lag.txt extra.txt alloc.txt
```

[Node scaling](NODES.md) covers nodes.txt and nodes-ce.txt.

[Large-model batch projections](BATCH.md) include the [parameter sweep](batch_scale.csv).

[GPT-2 and K2 Horizon gradient ZIP experiments](ZIP.md) includes dense, sparse and component results.

[Lossless codec comparison](CODECS.md) covers ZIP, Zstandard, 7z and ZPAQ.

[Reversible transforms before Zstandard](LAYOUT.md) compares sign separation, bit planes, scale differences and index packing.
