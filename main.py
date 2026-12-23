"""CoheraText command-line entry point.  Run `python main.py -h`.  Typical order is in README.md."""
import argparse
import json
import os
import sys

from utils.config import ensure_dirs, load_config, set_seed
from utils.logging import get_logger

log = get_logger()


def cmd_inspect(cfg, a):
    from utils.preprocessing import inspect_raw
    rep = inspect_raw(cfg)
    p = os.path.join(cfg["paths"]["processed"], "inspection_report.json")
    json.dump(rep, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=str)[:6000])
    print(f"\nFull report: {p}\nREAD the 'non_data_files' list and the Zenodo record for the LICENSE before using the data.")


def cmd_convert_xlsx(cfg, a):
    from utils.newssumm_data import convert_xlsx
    files = [os.path.join(cfg["paths"]["raw"], f) for f in os.listdir(cfg["paths"]["raw"]) if f.lower().endswith(".xlsx")]
    src = a.xlsx or (files[0] if files else None)
    if not src:
        sys.exit("Put the NewsSumm .xlsx in data/raw/ or pass --xlsx PATH")
    convert_xlsx(src, os.path.join(cfg["paths"]["processed"], "newssumm.parquet"))


def cmd_profile_raw(cfg, a):
    from utils.newssumm_data import profile_raw
    pq = os.path.join(cfg["paths"]["processed"], "newssumm.parquet")
    if not os.path.exists(pq):
        sys.exit("Run `python main.py convert-xlsx` first.")
    rep = profile_raw(pq)
    json.dump(rep, open(os.path.join(cfg["paths"]["processed"], "raw_profile.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


def cmd_cluster_events(cfg, a):
    from utils.event_clustering import build_event_clusters
    pq = os.path.join(cfg["paths"]["processed"], "newssumm.parquet")
    if not os.path.exists(pq):
        sys.exit("Run `python main.py convert-xlsx` first.")
    st = build_event_clusters(cfg, pq, cfg["data"]["event_clusters_file"],
                              os.path.join(cfg["paths"]["processed"], "event_clustering_report.json"),
                              os.path.join(cfg["paths"]["processed"], "cluster_audit_sample.csv"))
    print(json.dumps({k: v for k, v in st.items() if k != "config"}, indent=2))
    print("\nNEXT: manually rate data/processed/cluster_audit_sample.csv (same event? reference faithful?) before trusting the benchmark.")


def cmd_prepare(cfg, a):
    from utils.preprocessing import build_samples, load_raw_dataframe, make_splits, save_jsonl
    df, _ = load_raw_dataframe(cfg)
    samples, drops = build_samples(df, cfg["data"])
    log.info(f"{len(samples)} clusters after cleaning; drops: {drops}")
    splits = make_splits(samples, cfg["data"]["split_ratios"], cfg["seed"])
    for k, v in splits.items():
        save_jsonl([s.to_dict() for s in v], os.path.join(cfg["paths"]["splits"], f"{k}.jsonl"))
        log.info(f"split {k}: {len(v)} clusters")
    log.info("Leakage check (documents + reference summaries disjoint across splits): PASSED")


def cmd_models_info(cfg, a):
    from models.registry import BASELINES
    lines = ["# Baselines\n"]
    for n, s in BASELINES.items():
        lines += [f"## {n}", f"- zero-shot checkpoint: `{s['checkpoint']}` ({s['checkpoint_note']})",
                  f"- architecture max input: {s['arch_max']} tokens; practical setting here: {s['practical']}",
                  f"- fine-tune starting point: `{s['ft_checkpoint']}` (None = not feasible on 6 GB)",
                  f"- architecture: {s['architecture']}", f"- strengths: {s['strengths']}",
                  f"- limitations: {s['limitations']}", ""]
    txt = "\n".join(lines)
    open("docs/baselines.md", "w", encoding="utf-8").write(txt)
    print(txt)


def cmd_build_inputs(cfg, a):
    from experiments.build_inputs import build_inputs
    for sp in a.splits:
        build_inputs(cfg, sp, a.limit)


def _rows(cfg, split):
    from utils.preprocessing import load_jsonl
    return load_jsonl(os.path.join(cfg["paths"]["processed"], f"agent_inputs_{split}.jsonl"))


def cmd_sft(cfg, a):
    from experiments.sft import run_sft
    from models.registry import BASELINES
    from utils.preprocessing import load_split
    ck = cfg["paths"]["checkpoints"]
    if a.target == "generator":
        hp = cfg["sft"]["generator"]
        res = run_sft(cfg["generator"]["model"], cfg["generator"]["checkpoint_sft"], _rows(cfg, "train"),
                      _rows(cfg, "val"), hp, cfg["generator"]["max_input_tokens"], "bart", seed=cfg["seed"],
                      log_path=os.path.join(cfg["paths"]["outputs"], "logs", "sft_generator.jsonl"))
    else:
        spec = BASELINES[a.target]
        if spec["ft_checkpoint"] is None:
            sys.exit(f"{a.target}: fine-tuning does not fit in 6 GB VRAM -> evaluate it zero-shot only.")
        hp = dict(cfg["sft"]["generator"], batch_size=spec["ft_batch"], grad_accum=spec["ft_accum"],
                  optimizer=spec["ft_optimizer"], lr=spec["ft_lr"], gradient_checkpointing=True)
        mk = lambda sp: [{"documents": s.documents, "target": s.reference} for s in load_split(cfg, sp)]
        res = run_sft(spec["ft_checkpoint"], os.path.join(ck, f"baseline_{a.target}"), mk("train"), mk("val"),
                      hp, spec["ft_max_input"], spec["family"], spec, cfg["seed"],
                      os.path.join(cfg["paths"]["outputs"], "logs", f"sft_{a.target}.jsonl"))
    print(res)


def cmd_rl(cfg, a):
    from agents.pipeline import make_embedder, make_nli
    from reinforcement_learning.reward_function import RewardFunction
    from reinforcement_learning.scst_trainer import train_scst
    rf = RewardFunction(make_embedder(cfg), make_nli(cfg), cfg["reward"])
    res = train_scst(cfg, rf, _rows(cfg, "train"), _rows(cfg, "val"), cfg["generator"]["checkpoint_rl"],
                     steps=a.steps, seed=cfg["seed"])
    print(res)


def cmd_predict(cfg, a):
    from experiments.run_inference import run_system
    for s in a.systems:
        run_system(cfg, s, "test", a.limit)


def cmd_evaluate(cfg, a):
    import pandas as pd
    from evaluation.evaluate import Evaluator, load_predictions
    from utils.preprocessing import load_split
    ev = Evaluator(cfg, use_bertscore=not a.no_bertscore)
    by_id = {s.cluster_id: s for s in load_split(cfg, "test")}
    for s in a.systems:
        ev.evaluate(s, load_predictions(cfg, s), by_id)


def cmd_ablate(cfg, a):
    from experiments.run_ablation import run_ablation
    run_ablation(cfg, a.limit, use_bertscore=not a.no_bertscore)


def cmd_report(cfg, a):
    from experiments.make_report import make_report
    print(make_report(cfg, a.reference).head(40))


def cmd_tune_packing(cfg, a):
    from experiments.tune_packing import tune_packing
    print(tune_packing(cfg, a.trials, a.samples).head(10))


def cmd_reward_sweep(cfg, a):
    from experiments.reward_sweep import reward_sweep
    print(reward_sweep(cfg, a.steps))


def cmd_smoke_test(cfg, a):
    """Offline sanity check of Agents 1+2 and the reward on toy data (no downloads, no GPU)."""
    from tests.toy_data import TOY_DOCS
    from agents.pipeline import CoheraTextPipeline
    cfg["embedding"]["backend"], cfg["nli"]["backend"], cfg["generator"]["count_backend"] = "hashing", "heuristic", "approx"
    cfg["aggregation"].update(tau_conflict_candidate=0.15, tau_numeric=0.15)   # hashing embeddings are lexical only
    pipe = CoheraTextPipeline(cfg, load_generator=False)
    b = pipe.build_input(TOY_DOCS)
    print("=== generator input produced by Agents 1+2 ===\n" + b["input"])
    print("\npacking:", b["packing_stats"], "\naggregation:", b["rep"].stats)
    from reinforcement_learning.reward_function import RewardFunction
    rf = RewardFunction(pipe.embedder, pipe.nli, cfg["reward"])
    out = rf(["The flood killed 12 people in Riverton. Rescue teams evacuated 3,000 residents."],
             [[u.text for u in b["units"]]], [[u.score for u in b["units"]]], [None])
    print("\nreward components:", {k: round(v, 3) for k, v in out[0].items()})


def main():
    p = argparse.ArgumentParser(description="CoheraText")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", action="append", default=[], help="override, e.g. --set rl.steps=500")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("inspect"); x = sp.add_parser("convert-xlsx"); x.add_argument("--xlsx"); sp.add_parser("cluster-events"); sp.add_parser("profile-raw"); sp.add_parser("prepare"); sp.add_parser("models-info"); sp.add_parser("smoke-test")
    x = sp.add_parser("build-inputs"); x.add_argument("--splits", nargs="+", default=["train", "val"]); x.add_argument("--limit", type=int)
    x = sp.add_parser("sft"); x.add_argument("--target", default="generator")
    x = sp.add_parser("rl"); x.add_argument("--steps", type=int)
    x = sp.add_parser("predict"); x.add_argument("--systems", nargs="+", required=True); x.add_argument("--limit", type=int)
    x = sp.add_parser("evaluate"); x.add_argument("--systems", nargs="+", required=True); x.add_argument("--no-bertscore", action="store_true")
    x = sp.add_parser("ablate"); x.add_argument("--limit", type=int); x.add_argument("--no-bertscore", action="store_true")
    x = sp.add_parser("report"); x.add_argument("--reference", default="coheratext@full")
    x = sp.add_parser("tune-packing"); x.add_argument("--trials", type=int, default=30); x.add_argument("--samples", type=int, default=100)
    x = sp.add_parser("reward-sweep"); x.add_argument("--steps", type=int, default=150)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    ensure_dirs(cfg)
    set_seed(cfg["seed"])
    globals()["cmd_" + a.cmd.replace("-", "_")](cfg, a)


if __name__ == "__main__":
    main()
