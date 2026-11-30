import glob
import json
import os
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, roc_auc_score

# Paths (default to current repo directory; change to Google Drive paths if using Colab)
DATA_DIR = "."
RUNS_DIR = "runs"
RESULTS_DIR = "results_gbdt"
for d in [RUNS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

SEEDS = [0, 1, 2]
BUDGETS = [2e-4, 3e-4, 5e-4, 1e-3, 2e-3]


# ---------------------------------------------------------------------------
# Data loading & features (same format as routertraining_tranformers.ipynb)
# ---------------------------------------------------------------------------

def load_data(data_dir=DATA_DIR):
    arrays = np.load(f"{data_dir}/arrays.npz", allow_pickle=True)
    data = {
        "prompts": pd.read_parquet(f"{data_dir}/prompts.parquet"),
        "Y": arrays["Y"],
        "C": arrays["C"],
        "E": arrays["E"],
        "train_idx": arrays["train_idx"],
        "val_idx": arrays["val_idx"],
        "test_idx": arrays["test_idx"],
        "models": list(arrays["models"]),
        "probe_model": str(arrays["probe_model"]),
    }
    data["avg_cost"] = data["C"][data["train_idx"]].mean(axis=0)
    data["cheapest_first"] = np.argsort(data["avg_cost"])
    return data


def short_name(model):
    """'mistralai/mixtral-8x7b-chat' -> 'mixtral-8x7b-chat'."""
    return model.split("/")[-1][:20]


def make_features(data):
    """Frozen sentence embeddings + simple prompt length features."""
    texts = data["prompts"]["text"].fillna("").astype(str).tolist()
    char_len = np.array([len(t) for t in texts], dtype=np.float32)
    word_count = np.array([len(t.split()) for t in texts], dtype=np.float32)
    line_count = np.array([t.count("\n") + 1 for t in texts], dtype=np.float32)
    return np.column_stack([data["E"], char_len, word_count, line_count]).astype(np.float32)


# ---------------------------------------------------------------------------
# Boosted-Tree Router (one LightGBM binary classifier per LLM)
# ---------------------------------------------------------------------------

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def train_gbdt(X_train, Y_train, X_val, Y_val, seed):
    clfs = []
    for j in range(Y_train.shape[1]):
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_lambda=1.0,
            random_state=seed * 100 + j,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            X_train,
            Y_train[:, j],
            eval_set=[(X_val, Y_val[:, j])],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        clfs.append(clf)
    return clfs


def predict_logits(clfs, X):
    return np.column_stack([clf.predict(X, raw_score=True) for clf in clfs]).astype(np.float32)


def measure_latency_ms(clfs, x_one, repeats=50):
    for _ in range(5):
        for clf in clfs:
            clf.predict(x_one, raw_score=True)
    start = time.perf_counter()
    for _ in range(repeats):
        for clf in clfs:
            clf.predict(x_one, raw_score=True)
    return (time.perf_counter() - start) / repeats * 1000


def train_one(data, X, seed, out_dir=RUNS_DIR):
    condition = "query"
    run_name = f"gbdt_{condition}_seed{seed}"

    if os.path.exists(f"{out_dir}/{run_name}.npz"):
        print(f"skip {run_name} (already done)")
        return

    print(f"\n===== {run_name} =====", flush=True)
    tr, va, te = data["train_idx"], data["val_idx"], data["test_idx"]

    start = time.time()
    clfs = train_gbdt(X[tr], data["Y"][tr], X[va], data["Y"][va], seed)
    minutes = (time.time() - start) / 60

    val_logits = predict_logits(clfs, X[va])
    test_logits = predict_logits(clfs, X[te])
    val_probs = np.clip(sigmoid(val_logits), 1e-6, 1 - 1e-6)
    best_val = float(log_loss(data["Y"][va].ravel(), val_probs.ravel()))
    latency = measure_latency_ms(clfs, X[te[:1]])

    np.savez(f"{out_dir}/{run_name}.npz", val_logits=val_logits, test_logits=test_logits)
    info = dict(
        run=run_name,
        arch="gbdt",
        condition=condition,
        seed=seed,
        best_val_loss=best_val,
        train_minutes=minutes,
        latency_ms=latency,
        median_tokens=None,
    )
    json.dump(info, open(f"{out_dir}/{run_name}.json", "w"), indent=1)
    print(info, flush=True)


# ---------------------------------------------------------------------------
# Uniform Random Model Selector
# ---------------------------------------------------------------------------

def score_uniform_random(data, test_rows, best_cost, hard, seed):
    Y, C, models = data["Y"], data["C"], data["models"]
    rng = np.random.default_rng(seed)

    start = time.perf_counter()
    choices = rng.integers(0, len(models), size=len(test_rows))
    latency_ms = (time.perf_counter() - start) / len(test_rows) * 1000

    hits = Y[test_rows, choices]
    cost = C[test_rows, choices]
    shares = np.bincount(choices, minlength=len(models)) / len(choices)
    row = dict(
        router=f"random_seed{seed}",
        group="random",
        chosen_lambda=np.nan,
        mean_auc=0.5,
        accuracy=hits.mean(),
        cost_vs_best_model=cost.mean() / best_cost,
        hard_accuracy=hits[hard].mean(),
        most_picked=f"{short_name(models[shares.argmax()])} {shares.max():.0%}",
    )
    return row, hits, (cost.mean(), hits.mean()), latency_ms


# ---------------------------------------------------------------------------
# Evaluation (modeled directly on routertraining_tranformers.ipynb)
# ---------------------------------------------------------------------------

def main():
    data = load_data()
    print(
        "prompts:", len(data["prompts"]),
        "| train/val/test:", len(data["train_idx"]), len(data["val_idx"]), len(data["test_idx"]),
    )

    X = make_features(data)
    print("feature shape:", X.shape)

    for seed in SEEDS:
        train_one(data, X, seed=seed)
    print("\nAll GBDT runs finished.")

    Y, C = data["Y"], data["C"]
    val_rows, test_rows = data["val_idx"], data["test_idx"]
    models = data["models"]

    single_models = {m: (C[test_rows, j].mean(), Y[test_rows, j].mean()) for j, m in enumerate(models)}
    best_j = int(np.argmax([acc for _, acc in single_models.values()]))
    best_cost = C[test_rows, best_j].mean()

    oracle_choice = []
    for r in test_rows:
        correct = [j for j in data["cheapest_first"] if Y[r, j] == 1]
        oracle_choice.append(correct[0] if correct else data["cheapest_first"][0])
    oracle_choice = np.array(oracle_choice)
    oracle_point = (C[test_rows, oracle_choice].mean(), Y[test_rows, oracle_choice].mean())

    num_correct = Y[test_rows].sum(axis=1)
    hard = (num_correct >= 1) & ((num_correct == 1) | (Y[test_rows, best_j] == 0))

    # Cost-aware decision rule
    cost_weight = data["avg_cost"] / data["avg_cost"].max()
    lambdas = np.concatenate([[0], np.logspace(-3, 1, 400)])

    def choose_models(P, lam):
        return np.argmax(P - lam * cost_weight, axis=1)

    def pick_lambda(P_val, target=0.98):
        goal = target * Y[val_rows, best_j].mean()
        for lam in sorted(lambdas, reverse=True):
            if Y[val_rows, choose_models(P_val, lam)].mean() >= goal:
                return lam
        return 0.0

    def calibrate(val_logits, test_logits):
        temps = []
        for j in range(val_logits.shape[1]):
            loss_at = lambda t, col=j: log_loss(
                Y[val_rows, col], np.clip(sigmoid(val_logits[:, col] / t), 1e-6, 1 - 1e-6), labels=[0, 1]
            )
            temps.append(minimize_scalar(loss_at, bounds=(0.25, 5), method="bounded").x)
        temps = np.array(temps)
        return sigmoid(val_logits / temps), sigmoid(test_logits / temps)

    def score_router(name, P_val, P_test):
        lam = pick_lambda(P_val)
        choices = choose_models(P_test, lam)
        hits = Y[test_rows, choices]
        cost = C[test_rows, choices]
        shares = np.bincount(choices, minlength=len(models)) / len(choices)
        aucs = [roc_auc_score(Y[test_rows, j], P_test[:, j]) for j in range(len(models)) if 0 < Y[test_rows, j].mean() < 1]
        row = dict(
            router=name,
            chosen_lambda=round(lam, 4),
            mean_auc=np.mean(aucs),
            accuracy=hits.mean(),
            cost_vs_best_model=cost.mean() / best_cost,
            hard_accuracy=hits[hard].mean(),
            most_picked=f"{short_name(models[shares.argmax()])} {shares.max():.0%}",
        )
        picks = [choose_models(P_test, l) for l in lambdas]
        curve = [(C[test_rows, p].mean(), Y[test_rows, p].mean()) for p in picks]
        return row, hits, np.array(curve)

    def accuracy_at(P_test, budget):
        best_all, best_hard = np.nan, np.nan
        for lam in lambdas:
            picks = choose_models(P_test, lam)
            if C[test_rows, picks].mean() <= budget:
                hits = Y[test_rows, picks]
                if np.isnan(best_all) or hits.mean() > best_all:
                    best_all, best_hard = hits.mean(), hits[hard].mean()
        return best_all, best_hard

    # Fixed-budget table for GBDT runs
    budget_rows = []
    for info_file in sorted(glob.glob(f"{RUNS_DIR}/gbdt_*.json")):
        info = json.load(open(info_file))
        saved = np.load(info_file.replace(".json", ".npz"))
        _, P_test = calibrate(saved["val_logits"], saved["test_logits"])
        for b in BUDGETS:
            acc_all, acc_hard = accuracy_at(P_test, b)
            budget_rows.append({
                "condition": f"{info['arch']}:{info['condition']}",
                "seed": info["seed"],
                "budget": f"${b:g}",
                "all": acc_all,
                "hard": acc_hard,
            })

    budget_table = pd.DataFrame(budget_rows)
    print("\nAccuracy at fixed budgets (all):")
    print(budget_table.pivot_table(index="condition", columns="budget", values="all", aggfunc="mean").round(3))
    print("\nAccuracy at fixed budgets (hard):")
    print(budget_table.pivot_table(index="condition", columns="budget", values="hard", aggfunc="mean").round(3))

    # Score GBDT runs and Uniform Random selector
    results, hits_by_group, curves = [], {}, {}

    for info_file in sorted(glob.glob(f"{RUNS_DIR}/gbdt_*.json")):
        info = json.load(open(info_file))
        saved = np.load(info_file.replace(".json", ".npz"))
        P_val, P_test = calibrate(saved["val_logits"], saved["test_logits"])
        row, hits, curve = score_router(info["run"], P_val, P_test)
        group = f"{info['arch']}:{info['condition']}"
        row["group"] = group
        results.append(row)
        curves[info["run"]] = curve
        hits_by_group.setdefault(group, []).append(hits)

    random_points = []
    for seed in SEEDS:
        row, hits, pt, _ = score_uniform_random(data, test_rows, best_cost, hard, seed)
        results.append(row)
        random_points.append(pt)
        hits_by_group.setdefault("random", []).append(hits)
    random_point = tuple(np.mean(random_points, axis=0))

    # Summary table (mean and std across seeds)
    table = pd.DataFrame(results)
    table.to_csv(f"{RESULTS_DIR}/all_runs.csv", index=False)
    metrics = ["mean_auc", "accuracy", "cost_vs_best_model", "hard_accuracy"]
    summary = table.groupby("group")[metrics].agg(["mean", "std"]).round(3)
    summary.to_csv(f"{RESULTS_DIR}/summary.csv")
    print("\nSummary table:")
    print(summary)
    print("\nPer-run picks:")
    print(table[["router", "chosen_lambda", "most_picked"]])

    infos = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(f"{RUNS_DIR}/gbdt_*.json"))])
    if len(infos):
        print("\nLatency & training time:")
        print(infos.groupby("condition")[["latency_ms", "train_minutes"]].mean().round(2))

    # Paired bootstrap comparison: GBDT vs Uniform Random
    rng = np.random.default_rng(0)

    def paired_difference(a, b, mask=None, n_boot=2000):
        if mask is not None:
            a, b = a[mask], b[mask]
        boot = [(a[i] - b[i]).mean() for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
        return (a - b).mean(), np.percentile(boot, [2.5, 97.5])

    avg_hits = {g: np.mean(h, axis=0) for g, h in hits_by_group.items()}
    lines = []
    if "gbdt:query" in avg_hits and "random" in avg_hits:
        for label, mask in [("all", None), ("hard", hard)]:
            diff, ci = paired_difference(avg_hits["gbdt:query"], avg_hits["random"], mask)
            lines.append(f"gbdt:query vs random [{label}]: {diff:+.3f}  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    print("\nPaired comparisons:")
    print("\n".join(lines))
    open(f"{RESULTS_DIR}/paired_tests.txt", "w").write("\n".join(lines))

    # Accuracy vs cost plot (same style as routertraining_tranformers.ipynb)
    plt.figure(figsize=(7, 5))
    if "gbdt_query_seed0" in curves:
        c = curves["gbdt_query_seed0"]
        plt.plot(c[:, 0], c[:, 1], label="gbdt_query_seed0")
    plt.scatter(*random_point, marker="x", s=100, c="red", label="random")
    plt.scatter(*oracle_point, marker="*", s=150, label="oracle")
    for cost, acc in single_models.values():
        plt.scatter(cost, acc, s=10, c="gray")
    plt.xscale("log")
    plt.xlabel("average cost per query (USD)")
    plt.ylabel("accuracy")
    plt.legend()
    plt.savefig(f"{RESULTS_DIR}/cost_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved results to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
