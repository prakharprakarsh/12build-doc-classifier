"""Model selection + evaluation. Writes reports/metrics.json, reports/evaluation_results.md and figures.

    python -m training.evaluate

Protocol (see README for the reasoning):
1. leave-templates-out CV on the dev set to compare candidate models (GroupKFold by template family)
2. out-of-fold probabilities -> choose the review threshold (target accuracy on auto-accepted docs)
3. fit the selected model on dev, report on test_iid and test_unseen, sliced by risk factors
4. error analysis + latency benchmark
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from .common import (  # noqa: E402
    LABELS,
    SELECTED_MODEL,
    candidate_models,
    load_corpus,
    split,
    summarize,
    to_records,
)

warnings.filterwarnings("ignore", category=UserWarning)
REPORTS = Path("reports")
TARGET_AUTO_ACCURACY = 0.98


def cv_compare(dev: list[dict], n_splits: int = 4):
    groups = [d["template_id"] for d in dev]
    y = np.array([d["label"] for d in dev])
    recs = to_records(dev)
    results, oof = {}, {}
    for name, make in candidate_models().items():
        fold_metrics, proba_oof = [], np.zeros((len(dev), len(LABELS)))
        t0 = time.perf_counter()
        for tr, va in GroupKFold(n_splits=n_splits).split(recs, y, groups):
            model = make().fit([recs[i] for i in tr], y[tr])
            p = model.predict_proba([recs[i] for i in va])
            fold_metrics.append(summarize(y[va], p, model.classes_))
            for j, c in enumerate(model.classes_):
                proba_oof[va, LABELS.index(c)] = p[:, j]
        results[name] = {
            k: (float(np.mean([m[k] for m in fold_metrics])), float(np.std([m[k] for m in fold_metrics])))
            for k in fold_metrics[0]
        }
        results[name]["seconds"] = round(time.perf_counter() - t0, 1)
        oof[name] = proba_oof
        print(f"{name:22s} macro_f1={results[name]['macro_f1'][0]:.3f}±{results[name]['macro_f1'][1]:.3f} "
              f"acc={results[name]['accuracy'][0]:.3f} ece={results[name]['ece'][0]:.3f} ({results[name]['seconds']}s)")
    return results, oof, y


def risk_coverage(y, proba):
    conf = proba.max(1)
    correct = np.asarray(LABELS)[proba.argmax(1)] == y
    rows = []
    for t in np.round(np.arange(0.30, 0.96, 0.05), 2):
        m = conf >= t
        rows.append({"threshold": float(t), "coverage": float(m.mean()),
                     "auto_accuracy": float(correct[m].mean()) if m.any() else 1.0})
    return rows


def family_breakdown(dev, y, proba, t):
    """Out-of-fold accuracy per template family = 'how well do we do on a style we never saw'."""
    pred = np.asarray(LABELS)[proba.argmax(1)]
    conf = proba.max(1)
    fams = defaultdict(list)
    for i, d in enumerate(dev):
        fams[d["template_id"]].append(i)
    out = {}
    for fam, ix in sorted(fams.items()):
        wrong = [pred[i] for i in ix if pred[i] != y[i]]
        top_conf = max(set(wrong), key=wrong.count) if wrong else "-"
        out[fam] = {"n": len(ix), "accuracy": float(np.mean(pred[ix] == y[ix])),
                    "review_rate": float(np.mean(conf[ix] < t)),
                    "confidently_wrong": float(np.mean((pred[ix] != y[ix]) & (conf[ix] >= t))),
                    "main_confusion": top_conf}
    return out


def choose_threshold(rows, target=TARGET_AUTO_ACCURACY):
    ok = [r for r in rows if r["auto_accuracy"] >= target]
    best = min(ok, key=lambda r: r["threshold"]) if ok else rows[-1]
    return {**best, "target": target, "target_met": bool(ok)}


def at_threshold(y, proba, classes, t):
    conf = proba.max(1)
    pred = np.asarray(classes)[proba.argmax(1)]
    m = conf >= t
    return {"threshold": t, "coverage": float(m.mean()),
            "auto_accuracy": float((pred[m] == y[m]).mean()) if m.any() else None,
            "review_rate": float(1 - m.mean()),
            "accuracy_in_review_bucket": float((pred[~m] == y[~m]).mean()) if (~m).any() else None}


def slices(docs, y, pred, conf, t):
    keys = {"filename_kind": lambda d: d["filename_kind"], "scanned": lambda d: str(d["scanned"]),
            "lang": lambda d: d["lang"], "ocr_noise": lambda d: str(d["ocr_noise"]),
            "truncated": lambda d: str(d["truncated"])}
    out = {}
    for key, fn in keys.items():
        buckets = defaultdict(list)
        for i, d in enumerate(docs):
            buckets[fn(d)].append(i)
        out[key] = {v: {"n": len(ix), "accuracy": float(np.mean(pred[ix] == y[ix])),
                        "review_rate": float(np.mean(conf[ix] < t))} for v, ix in sorted(buckets.items())}
    return out


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_risk_coverage(rows_by_name, chosen, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, rows in rows_by_name.items():
        ax.plot([r["coverage"] for r in rows], [r["auto_accuracy"] for r in rows], marker="o", ms=3, label=name)
    ax.axhline(chosen["target"], ls="--", color="grey", lw=1)
    ax.scatter([chosen["coverage"]], [chosen["auto_accuracy"]], s=90, facecolors="none", edgecolors="red",
               label=f"chosen t={chosen['threshold']:.2f}")
    ax.set_xlabel("coverage (share auto-accepted)")
    ax.set_ylabel("accuracy on auto-accepted")
    ax.set_title("Risk-coverage (leave-templates-out CV, out-of-fold)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_reliability(y, proba, classes, path):
    conf = proba.max(1)
    correct = np.asarray(classes)[proba.argmax(1)] == y
    edges = np.linspace(0, 1, 11)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey")
    ax.plot(xs, ys, marker="o")
    for x, yv, n in zip(xs, ys, ns, strict=True):
        ax.annotate(str(n), (x, yv), fontsize=7, xytext=(3, -10), textcoords="offset points")
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("observed accuracy")
    ax.set_title("Reliability (test_unseen)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def latency_benchmark(model, recs, n=300):
    model.predict_proba(recs[:1])  # warm
    times = []
    for r in recs[:n]:
        t0 = time.perf_counter()
        model.predict_proba([r])
        times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99))}


def fmt(m):
    return f"{m[0]:.3f} ± {m[1]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.95, help="target accuracy on auto-accepted docs")
    ap.add_argument("--model", default=SELECTED_MODEL, help="model to evaluate on the test sets")
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)

    docs = load_corpus()
    dev, test_iid, test_unseen, held_out = split(docs)
    print(f"dev={len(dev)} test_iid={len(test_iid)} test_unseen={len(test_unseen)} held-out families={held_out}")

    cv, oof, y_dev = cv_compare(dev)
    rc = {n: risk_coverage(y_dev, oof[n]) for n in (args.model, "svm_hybrid_calibrated", "lr_ngrams", "keyword_rules")}
    chosen = choose_threshold(rc[args.model], args.target)
    per_family = family_breakdown(dev, y_dev, oof[args.model], chosen["threshold"])
    plot_risk_coverage(rc, chosen, REPORTS / "risk_coverage.png")
    print("chosen threshold:", chosen)

    make = candidate_models()[args.model]
    model = make().fit(to_records(dev), [d["label"] for d in dev])
    rules = candidate_models()["keyword_rules"]()
    t = chosen["threshold"]

    test_results = {}
    for name, part in (("test_iid", test_iid), ("test_unseen", test_unseen)):
        y = np.array([d["label"] for d in part])
        recs = to_records(part)
        p = model.predict_proba(recs)
        pred = np.asarray(model.classes_)[p.argmax(1)]
        conf = p.max(1)
        pr = rules.predict_proba(recs)
        test_results[name] = {
            "n": len(part),
            "model": summarize(y, p, model.classes_),
            "keyword_rules": summarize(y, pr, rules.classes_),
            "at_threshold": at_threshold(y, p, model.classes_, t),
            "per_class": classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0),
            "slices": slices(part, y, pred, conf, t),
        }
        plot_confusion(y, pred, f"{args.model} on {name}", REPORTS / f"confusion_{name}.png")
        if name == "test_unseen":
            plot_reliability(y, p, model.classes_, REPORTS / "reliability_test_unseen.png")
            wrong = np.where(pred != y)[0]
            wrong = wrong[np.argsort(-conf[wrong])][:12]
            errors = [{"id": part[i]["id"], "true": y[i], "pred": pred[i], "confidence": round(float(conf[i]), 3),
                       "template": part[i]["template_id"], "file_name": part[i]["file_name"],
                       "filename_kind": part[i]["filename_kind"], "scanned": part[i]["scanned"],
                       "snippet": part[i]["text"][:140].replace("\n", " / ")} for i in wrong]
            test_results[name]["top_errors"] = errors

    latency = latency_benchmark(model, to_records(test_iid))
    metrics = {"selected_model": args.model, "held_out_families": held_out,
               "sizes": {"dev": len(dev), "test_iid": len(test_iid), "test_unseen": len(test_unseen)},
               "cv": cv, "risk_coverage": rc, "target_auto_accuracy": args.target, "cv_per_family": per_family, "chosen_threshold": chosen, "tests": test_results,
               "latency_single_doc_classify": latency}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    write_markdown(metrics)
    print(json.dumps({k: {"model": v["model"], "rules": v["keyword_rules"], "at_t": v["at_threshold"]}
                      for k, v in test_results.items()}, indent=1))
    print("latency", latency)


def write_markdown(m):
    L = ["# Evaluation results (generated by `python -m training.evaluate`)", "",
         f"Selected model: **{m['selected_model']}**. Held-out template families (test_unseen): "
         + ", ".join(f"`{h}`" for h in m["held_out_families"]), "",
         f"Sizes: dev={m['sizes']['dev']}, test_iid={m['sizes']['test_iid']}, test_unseen={m['sizes']['test_unseen']}", "",
         "## 1. Model selection: leave-templates-out CV on dev (mean ± std over 4 folds)", "",
         "| model | macro-F1 | accuracy | log loss | ECE | fit+predict time |", "|---|---|---|---|---|---|"]
    for name, r in sorted(m["cv"].items(), key=lambda kv: -kv[1]["macro_f1"][0]):
        L.append(f"| {name} | {fmt(r['macro_f1'])} | {fmt(r['accuracy'])} | {fmt(r['log_loss'])} | {fmt(r['ece'])} | {r['seconds']}s |")
    c = m["chosen_threshold"]
    L += ["", "## 2. Review threshold (chosen on out-of-fold CV predictions, not on test)", "",
          f"Target: ≥ {m['target_auto_accuracy']:.0%} accuracy on auto-accepted documents. "
          f"Chosen threshold **{c['threshold']:.2f}** → CV coverage {c['coverage']:.1%}, auto-accuracy {c['auto_accuracy']:.1%}.",
          "", "![risk coverage](risk_coverage.png)", "",
          "### Out-of-fold accuracy per template family (each family scored while unseen)", "",
          "| family | n | accuracy | review rate @t | confidently wrong @t | main confusion |", "|---|---|---|---|---|---|"]
    for fam, r in sorted(m["cv_per_family"].items(), key=lambda kv: kv[1]["accuracy"]):
        L.append(f"| {fam} | {r['n']} | {r['accuracy']:.3f} | {r['review_rate']:.1%} | {r['confidently_wrong']:.1%} | {r['main_confusion']} |")
    L += ["", "## 3. Test results", "",
          "| test set | n | model macro-F1 | model acc | rules macro-F1 | rules acc | ECE | coverage @t | auto-acc @t | acc in review bucket |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in m["tests"].items():
        a = r["at_threshold"]
        L.append(f"| {name} | {r['n']} | {r['model']['macro_f1']:.3f} | {r['model']['accuracy']:.3f} | "
                 f"{r['keyword_rules']['macro_f1']:.3f} | {r['keyword_rules']['accuracy']:.3f} | {r['model']['ece']:.3f} | "
                 f"{a['coverage']:.1%} | {a['auto_accuracy']:.1%} | "
                 f"{(a['accuracy_in_review_bucket'] or 0):.1%} |")
    for name, r in m["tests"].items():
        L += ["", f"### Per class — {name}", "", "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
        for c_ in LABELS:
            pc = r["per_class"][c_]
            L.append(f"| {c_} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['f1-score']:.3f} | {int(pc['support'])} |")
        L += ["", f"![confusion {name}](confusion_{name}.png)", "", f"### Slices — {name}", "",
              "| slice | value | n | accuracy | review rate |", "|---|---|---|---|---|"]
        for key, vals in r["slices"].items():
            for v, s in vals.items():
                L.append(f"| {key} | {v} | {s['n']} | {s['accuracy']:.3f} | {s['review_rate']:.1%} |")
    L += ["", "![reliability](reliability_test_unseen.png)", "", "## 4. Most confident errors (test_unseen)", "",
          "| true | predicted | conf | template | file name | snippet |", "|---|---|---|---|---|---|"]
    for e in m["tests"]["test_unseen"].get("top_errors", []):
        L.append(f"| {e['true']} | {e['pred']} | {e['confidence']} | {e['template'].split('/')[1]} | `{e['file_name']}` "
                 f"({e['filename_kind']}{', scanned' if e['scanned'] else ''}) | {e['snippet'][:90].replace('|', '/')} |")
    lat = m["latency_single_doc_classify"]
    L += ["", "## 5. Latency (model only, single document, 1 CPU core of this laptop/VM)", "",
          f"p50 {lat['p50_ms']:.1f} ms · p95 {lat['p95_ms']:.1f} ms · p99 {lat['p99_ms']:.1f} ms", ""]
    (REPORTS / "evaluation_results.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
