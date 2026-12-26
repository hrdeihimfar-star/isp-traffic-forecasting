# Adaptive ISP traffic forecasting

**Accuracy–Latency Trade-offs in Adaptive Model Routing for Network Traffic Forecasting**

Private research snapshot for DLinear / PatchTST experiments on CPU. Check data, manuscript and model rights before sharing. This snapshot is not an independent temporal replication.

- [راهنمای فارسی Git و بازیابی](Git_Guide_FA.md)
- [V1](ISP/README_FA.md) · [V2](Adaptive_ISP_Forecasting_V2/README_FA.md) · [Protocol](Adaptive_ISP_Forecasting_V2/PROTOCOL_FA.md)
- [Revised paper](paper/ISP_Routing_Revised.pdf) · [Audit](Revision_Audit.xlsx)

Run `python verify.py` with Python 3.11. In a fresh clone extract the V1 archives from `archives/v1` into `ISP/results/` and the V2 set from `archives/v2` into the repository root. Open only the first volume of each multipart set. Then run `python verify.py --restored`. Only use trusted model checkpoints. Never overwrite existing runs or modify the H6 lock. The original V2 snapshot is read by `revision_audit.py` from `./results_v2/`; the V2 runner uses its own working output directory. The audit overwrites two tracked outputs: use a separate working copy. No training is needed for restoration.

`SHA256SUMS.txt` identifies the initial snapshot, not later edits. Verify against the original tag. `SUPPLEMENT.sha256` refers to the separately distributed revision supplement, not included in the Git tree.
