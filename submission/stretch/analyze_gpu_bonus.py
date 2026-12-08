"""Replay S1 and S2 from the Kaggle manifests, logs and raw rollouts."""

from itertools import groupby
from pathlib import Path
from statistics import fmean

from rlvr.dynamic_sampling import DynamicSampler
from rlvr.evidence import load_manifest, read_jsonl, sha256, write_json
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line, weak_verifier


EVIDENCE = Path("submission/stretch/evidence")


def read_run(directory, variant, reward_names):
    manifest = load_manifest("own", directory)
    meta = manifest["train"][variant]
    logs = read_jsonl(directory / f"{variant}_log.jsonl")
    rows = read_jsonl(directory / f"{variant}_rollouts.jsonl")
    config = meta["config"]
    if (meta["smoke"] or [log["step"] for log in logs] != list(range(1, config["max_steps"] + 1))
            or any(row["variant"] != variant or set(row["rewards"]) != reward_names for row in rows)):
        raise ValueError(f"Log hoặc callback không khớp với run {directory}")

    g = config["num_generations"]
    generations = []
    for generation, generation_rows in groupby(rows, key=lambda row: row["generation"]):
        if generation != len(generations) + 1:
            raise ValueError(f"Thiếu hoặc trùng generation ở {directory}")
        groups = []
        for group, group_rows in groupby(generation_rows, key=lambda row: row["group"]):
            samples = list(group_rows)
            if (group != len(groups) or [row["sample_idx"] for row in samples] != list(range(g))
                    or len({row["id"] for row in samples}) != 1):
                raise ValueError(f"Rollout thiếu hoặc lẫn nhóm ở {directory}")
            groups.append([row["advantage"] for row in samples])
        generations.append(groups)
    if len(generations) != meta["generations"]:
        raise ValueError(f"Sai số lượt sinh ghi trong {directory}")
    return meta, logs, rows, generations


def compare_config(baseline, extra, changed):
    for key in ("seed", "model", "revision", "training_ids", "data_sha256", "hardware"):
        if baseline[key] != extra[key]:
            raise ValueError(f"Điều kiện đối chứng khác nhau ở {key}")
    if baseline["seed"] != 22 or baseline["data_sha256"] != sha256("results/data/train_grpo.jsonl"):
        raise ValueError("Run bonus không khớp dữ liệu GRPO seed 22")
    before, after = baseline["config"], extra["config"]
    changes = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    if changes != {"output_dir", *changed}:
        raise ValueError(f"Các khóa trainer thay đổi ngoài dự kiến: {sorted(changes)}")


def summarize_run(run):
    meta, logs, rows, _ = run
    weak = [weak_verifier(row["text"], row["answer"]) for row in rows]
    strict = [verify_final_line(row["text"], row["answer"], row["truncated"]) for row in rows]
    logged_rewards = [log["reward"] for log in logs]
    return {
        "steps": len(logs), "generations": meta["generations"], "wall_seconds": meta["wall_seconds"],
        "rollouts": len(rows), "weak_positive": int(sum(weak)), "strict_positive": int(sum(strict)),
        "weak_only_positive": sum(w > s for w, s in zip(weak, strict, strict=True)),
        "first5_train_reward": fmean(logged_rewards[:5]),
        "last5_train_reward": fmean(logged_rewards[-5:]),
    }


def replay_sampling(events, generations):
    if not events:
        raise ValueError("Thiếu các sự kiện Dynamic Sampling của S2")
    overall = dict(batches=len(events), generated=0, kept=0, filled=0, discarded=0, extra_generated=0)
    rounds = iter(generations)
    for event in events:
        sampler = DynamicSampler(event["need"])
        round_sizes = []
        while not sampler.done():
            groups = next(rounds, None)
            if groups is None or len(groups) != sampler.missing():
                raise ValueError("Kích thước vòng sinh không khớp kế hoạch bù nhóm")
            round_sizes.append(len(groups))
            sampler.offer(groups)
        plan = sampler.take()
        if (event != dict(plan, round_groups=round_sizes)
                or len(plan["kept"]) + len(plan["filled"]) != plan["need"]):
            raise ValueError("Chấm lại Dynamic Sampling khác manifest")
        overall["generated"] += plan["groups_generated"]
        overall["kept"] += len(plan["kept"])
        overall["filled"] += len(plan["filled"])
        overall["discarded"] += plan["groups_generated"] - len(plan["kept"]) - len(plan["filled"])
        overall["extra_generated"] += sum(round_sizes[1:])
    if next(rounds, None) is not None:
        raise ValueError("Còn lượt sinh không thuộc batch được ghi trong manifest")
    return overall


def main():
    c1_rewards = {"correctness_reward", "format_reward"}
    baseline = read_run(Path("results/own"), "grpo", c1_rewards)
    weak = read_run(EVIDENCE / "s1-weak", "weak", {"weak_reward"})
    online = read_run(EVIDENCE / "s2-online", "grpo", c1_rewards)
    compare_config(baseline[0], weak[0], {"reward_weights"})
    compare_config(baseline[0], online[0], set())
    if baseline[0]["dynamic_sampling"] is not None or weak[0]["dynamic_sampling"] is not None:
        raise ValueError("Run GRPO gốc và S1 phải tắt Dynamic Sampling")
    bank = read_jsonl("data/hack_bank.jsonl")
    summary = {
        "seed": baseline[0]["seed"], "training_ids": len(baseline[0]["training_ids"]),
        "fpr": false_positive_rates(bank), "fpr_negative_cases": sum(not row["label"] for row in bank),
        "grpo_baseline": summarize_run(baseline), "s1_weak": summarize_run(weak),
        "s2_online": summarize_run(online) | {
            "sampling": replay_sampling(online[0]["dynamic_sampling"], online[3]),
        },
    }
    write_json(EVIDENCE / "summary.json", summary)


if __name__ == "__main__":
    main()
