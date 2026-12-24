# MUSE VM Arena Runbook

One-command unattended execution for offline balance & trace generation (stdlib Python 3.12+, zero external dependencies).

## Quick Launch

```bash
# 1. Vanilla vs 8 Royal classes (8 matches)
python sim/muse_arena.py --suite vanilla_vs_all --games-per-pair 2 --seed 42

# 2. Full 8-class round-robin (28 unordered pairs)
python sim/muse_arena.py --suite class_round_robin --games-per-pair 2 --seed 100

# 3. Full suite (vanilla + round-robin + king challenge)
python sim/muse_arena.py --suite all --games-per-pair 2 --seed 42
```

## Outputs
- **Decision Traces (20 canonical features per legal action)**: `sim/logs/muse_traces.jsonl`
- **Human-Readable Report (winrates, avg steps, skill counts, `T01..` transcripts)**: `sim/reports/muse_summary.md`

## Distillation Follow-Up
```bash
python sim/distill_weights.py --traces sim/logs/muse_traces.jsonl --out sim/exports/distilled_weights.json --benchmark-games 100
```
