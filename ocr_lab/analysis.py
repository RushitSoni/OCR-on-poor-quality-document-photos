"""
STAGE 11 at scale: evaluation, result storage and analysis.

Reads the saved predictions of ONE dataset, compares them with the VLM gold
and writes (all under results/<dataset>/analysis/):

  metrics.csv              one row per (image, engine, mode)
  summary_text.csv         clean pages: mean/median CER, WER, F1, time ...
  summary_negatives.csv    neg_* images: false-positive rate, hallucinated chars
  summary_by_condition.csv clean vs degraded (blur, noisy, ...) per engine/mode
  cer_by_condition.csv     same as a pivot, with "+vs clean" columns
  cer_pivot.csv            image x (engine, mode) CER table
  gold_quality.csv         VLM gold vs your human reference (where available)
  plots/*.png              charts
  diffs/*.html             gold-vs-prediction diffs of the worst cases
  REPORT.md                human-readable summary
"""
from __future__ import annotations

import difflib
import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .config import RESULTS_DIR
from .data_sources import classify, receipt_test_info
from .gold import load_gold
from .metrics import negative_metrics, text_metrics

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# 1. per-image metrics
# ------------------------------------------------------------------
def build_metrics(dataset: str) -> tuple[pd.DataFrame, dict]:
    pred_root = RESULTS_DIR / dataset / "predictions"
    rows, missing_gold = [], set()
    test_info = receipt_test_info() if config.base_dataset(dataset) == "receipt_test" else {}
    for result_file in sorted(pred_root.glob("*__*/*/result.json")):
        res = json.loads(result_file.read_text(encoding="utf-8"))
        gold = load_gold(dataset, res["image_id"])
        if gold is None:
            missing_gold.add(res["image_id"])
            continue
        row = {"dataset": dataset, "image_id": res["image_id"], "split": res["split"],
               "engine": res["engine"], "mode": res["mode"], "error": res.get("error"),
               "ocr_time_s": res.get("ocr_time_s"), "prep_time_s": res.get("prep_time_s"),
               "n_regions": res.get("n_regions"), "n_accepted": res.get("n_accepted"),
               "mean_conf": res.get("mean_conf")}
        # split/condition come from the NAME (ignores stale flags in old result files)
        split, condition = (classify(res["image_id"]) if dataset == "study5"
                            else (res["split"], "clean"))
        if config.base_dataset(dataset) == "receipt_test":
            info = test_info.get(res["image_id"])
            condition = info["condition"] if info else "no_text"
            row["receipt"] = info["source"] if info else None
        row["split"], row["condition"] = split, condition
        row["total_time_s"] = ((row["ocr_time_s"] or 0) + (row["prep_time_s"] or 0)
                               if not res.get("error") else None)
        pred = res.get("text", "")
        if res.get("error"):
            row["eval_type"] = "error"
        elif split == "negative":
            row["eval_type"] = "negative"
            row.update(negative_metrics(pred))
        else:
            tm = text_metrics(gold, pred)
            if not tm:                                 # VLM said "no text"
                row["eval_type"] = "gold_empty"
            else:
                row["eval_type"] = "text"
                row.update(tm)
                row["cer_raw"] = text_metrics(gold, res.get("text_raw", ""))["cer"]
        rows.append(row)
    df = pd.DataFrame(rows)
    return df, {"missing_gold": sorted(missing_gold)}


# ------------------------------------------------------------------
# 2. summaries
# ------------------------------------------------------------------
def summarize(df: pd.DataFrame):
    text = df[df["eval_type"] == "text"]
    summary = pd.DataFrame()
    if not text.empty:
        g = text.groupby(["engine", "mode"])
        summary = g.agg(n_images=("image_id", "count"),
                        cer_mean=("cer", "mean"), cer_median=("cer", "median"),
                        wer_mean=("wer", "mean"), f1_mean=("token_f1", "mean"),
                        exact_match_rate=("exact_match", "mean"),
                        cer_raw_mean=("cer_raw", "mean"),
                        conf_mean=("mean_conf", "mean"),
                        time_mean_s=("total_time_s", "mean")).reset_index()
        errors = df[df["eval_type"] == "error"].groupby(["engine", "mode"]).size()
        summary["failures"] = [int(errors.get((e, m), 0))
                               for e, m in zip(summary["engine"], summary["mode"])]
        summary = summary.sort_values("cer_mean").reset_index(drop=True)

    neg = df[df["eval_type"] == "negative"]
    neg_summary = pd.DataFrame()
    if not neg.empty:
        neg_summary = neg.groupby(["engine", "mode"]).agg(
            n_images=("image_id", "count"),
            false_positive_rate=("false_positive", "mean"),
            hallucinated_chars_mean=("hallucinated_alnum_chars", "mean"),
            hallucinated_chars_max=("hallucinated_alnum_chars", "max"),
        ).reset_index().sort_values("hallucinated_chars_mean")
    return summary, neg_summary


def gold_quality(dataset: str) -> pd.DataFrame:
    """Compare VLM gold against YOUR human references (if you have any)."""
    rows = []
    if dataset != "study5":
        return pd.DataFrame()
    for p in config.HUMAN_GT_DIR.glob("*.txt"):
        image_id = "01_machine_learning" if p.stem == "reference" else p.stem
        vlm = load_gold(dataset, image_id)
        if not vlm:
            continue
        m = text_metrics(p.read_text(encoding="utf-8"), vlm)
        if m:
            rows.append({"image_id": image_id, "human_vs_vlm_cer": m["cer"],
                         "human_vs_vlm_wer": m["wer"], "token_f1": m["token_f1"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# 3. plots
# ------------------------------------------------------------------
def _label(engine, mode):
    return f"{engine}\n({mode})"


def make_plots(df, summary, neg_summary, plot_dir) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    text = df[df["eval_type"] == "text"]

    if not summary.empty:
        modes = sorted(summary["mode"].unique())
        engines = list(dict.fromkeys(summary.sort_values("cer_mean")["engine"]))
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        for ax, (col, title) in zip(axes, [("cer_mean", "Mean CER (lower is better)"),
                                           ("wer_mean", "Mean WER (lower is better)"),
                                           ("f1_mean", "Mean token F1 (higher is better)")]):
            width = 0.8 / max(1, len(modes))
            for k, mode in enumerate(modes):
                vals = [summary[(summary.engine == e) & (summary["mode"] == mode)][col]
                        for e in engines]
                vals = [v.iloc[0] if len(v) else np.nan for v in vals]
                ax.bar(np.arange(len(engines)) + k * width, vals, width, label=mode)
            ax.set_xticks(np.arange(len(engines)) + width * (len(modes) - 1) / 2)
            ax.set_xticklabels(engines, rotation=20)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / "metrics_by_engine.png", dpi=150)
        plt.close(fig)

        # CER distribution
        combos = [(e, m) for e, m in zip(summary["engine"], summary["mode"])]
        data = [text[(text.engine == e) & (text["mode"] == m)]["cer"].values for e, m in combos]
        fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(combos)), 5))
        ax.boxplot(data, showmeans=True)            # (labels= was renamed in mpl 3.9)
        ax.set_xticklabels([_label(e, m) for e, m in combos])
        ax.set_ylabel("CER per image")
        ax.set_title("CER distribution per engine/mode (sorted by mean CER)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / "cer_boxplot.png", dpi=150)
        plt.close(fig)

        # speed vs accuracy
        fig, ax = plt.subplots(figsize=(8, 6))
        for _, r in summary.iterrows():
            ax.scatter(r["time_mean_s"], r["cer_mean"], s=80)
            ax.annotate(f"{r['engine']}/{r['mode']}", (r["time_mean_s"], r["cer_mean"]),
                        fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("Mean time per image (s, CPU)")
        ax.set_ylabel("Mean CER")
        ax.set_title("Speed vs accuracy (bottom-left is best)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_dir / "speed_vs_cer.png", dpi=150)
        plt.close(fig)

        # image x engine heatmap (only if readable)
        pivot = text.pivot_table(index="image_id", columns=["engine", "mode"], values="cer")
        if 0 < len(pivot) <= 40:
            fig, ax = plt.subplots(figsize=(max(8, 1.0 * pivot.shape[1]),
                                            max(4, 0.35 * len(pivot) + 2)))
            im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r",
                           vmin=0, vmax=min(1.0, np.nanmax(pivot.values)))
            ax.set_xticks(range(pivot.shape[1]))
            ax.set_xticklabels([_label(e, m) for e, m in pivot.columns], fontsize=8)
            ax.set_yticks(range(len(pivot)))
            ax.set_yticklabels(pivot.index, fontsize=8)
            if len(pivot) <= 12:
                for i in range(pivot.shape[0]):
                    for j in range(pivot.shape[1]):
                        v = pivot.values[i, j]
                        if not np.isnan(v):
                            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
            fig.colorbar(im, label="CER")
            ax.set_title("CER per image (green = good)")
            fig.tight_layout()
            fig.savefig(plot_dir / "cer_heatmap.png", dpi=150)
            plt.close(fig)

    if not neg_summary.empty:
        fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(neg_summary)), 5))
        labels = [_label(e, m) for e, m in zip(neg_summary.engine, neg_summary["mode"])]
        ax.bar(labels, neg_summary["hallucinated_chars_mean"])
        ax.set_ylabel("Mean hallucinated alphanumeric chars per no-text image")
        ax.set_title("Negative samples: lower is better (0 = no hallucination)")
        ax.grid(axis="y", alpha=0.3)
        plt.setp(ax.get_xticklabels(), fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / "negatives_hallucination.png", dpi=150)
        plt.close(fig)


def write_diffs(dataset, df, diff_dir, top_k: int = 3) -> None:
    text = df[df["eval_type"] == "text"]
    if text.empty:
        return
    diff_dir.mkdir(parents=True, exist_ok=True)
    for (engine, mode), grp in text.groupby(["engine", "mode"]):
        for _, r in grp.nlargest(top_k, "cer").iterrows():
            res = json.loads((RESULTS_DIR / dataset / "predictions" / f"{engine}__{mode}"
                              / r["image_id"] / "result.json").read_text(encoding="utf-8"))
            html = difflib.HtmlDiff(wrapcolumn=70).make_file(
                load_gold(dataset, r["image_id"]).splitlines(), res["text"].splitlines(),
                "VLM gold", f"{engine}/{mode}")
            (diff_dir / f"{engine}__{mode}__{r['image_id']}.html").write_text(
                html, encoding="utf-8")


# ------------------------------------------------------------------
# 4. report
# ------------------------------------------------------------------
def _md(df: pd.DataFrame, floats: int = 3) -> str:
    if df.empty:
        return "_no data_"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [f"{v:.{floats}f}" if isinstance(v, (float, np.floating)) else str(v)
                 for v in r]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def write_report(dataset, df, summary, neg_summary, quality, info, path,
                 cond_pivot=None, receipt_pivot=None) -> None:
    gold_models = {}
    for meta in (config.GOLD_DIR / dataset).glob("*.json"):
        m = json.loads(meta.read_text(encoding="utf-8")).get("model")
        gold_models[m] = gold_models.get(m, 0) + 1
    lines = [f"# OCR benchmark report - dataset `{dataset}`", "",
             f"* Images evaluated: {df['image_id'].nunique() if not df.empty else 0}",
             f"* Gold source: VLM on Groq free tier -> {gold_models or 'n/a'}",
             f"* Images without gold (skipped): {len(info['missing_gold'])}", ""]

    if not summary.empty:
        best = summary.iloc[0]
        lines += ["## Clean text images (agreement with VLM gold)", "",
                  f"**Best by mean CER:** `{best['engine']}` / `{best['mode']}` "
                  f"(CER {best['cer_mean']:.3f}, WER {best['wer_mean']:.3f}, "
                  f"F1 {best['f1_mean']:.3f}).", "",
                  _md(summary), ""]
        # classical vs e2e per engine
        pv = summary.pivot(index="engine", columns="mode", values="cer_mean")
        if {"classical", "e2e"} <= set(pv.columns):
            pv["e2e_minus_classical"] = pv["e2e"] - pv["classical"]
            lines += ["### Your classical pipeline vs the engine's own detector (mean CER)", "",
                      _md(pv.reset_index()),
                      "", "Negative `e2e_minus_classical` = the engine's built-in detector "
                      "beats your Otsu+dilate+contour detector.", ""]
    if cond_pivot is not None and not cond_pivot.empty:
        lines += ["## Clean vs degraded pages (mean CER)", "",
                  _md(cond_pivot.reset_index()), ""]
    if receipt_pivot is not None:
        lines += ["## Mean CER per receipt (all its versions)", "",
                  _md(receipt_pivot.reset_index()), ""]
    if not neg_summary.empty:
        lines += ["## Negative (no-text) images", "", _md(neg_summary), ""]
    if not quality.empty:
        lines += ["## Gold quality check (VLM vs your human reference)", "", _md(quality), ""]
    if info["missing_gold"]:
        lines += ["## Missing gold", "", ", ".join(info["missing_gold"]), ""]
    lines += ["## How to read this", "",
              "* Scores are **agreement with the VLM**, not true accuracy. If the VLM "
              "makes mistakes, they count against (or for) the engines.",
              "* `classical` = your stages 1-8 detector/cropper + the engine as recogniser; "
              "`e2e` = the engine's own detector + recogniser.",
              "* CER is order-sensitive. For multi-column layouts (receipts) also look at "
              "`token_f1`, which ignores line order.",
              "* Confidence threshold (stage 10) is applied on a 0-100 scale to all engines; "
              "engines without confidence (keras-ocr) are never filtered."]
    path.write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------
def analyze(dataset: str) -> None:
    out = RESULTS_DIR / dataset / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df, info = build_metrics(dataset)
    if df.empty:
        logger.error("No predictions with gold found for '%s'. Run gold + ocr first.", dataset)
        return
    df.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")

    # headline ranking: clean pages + true no-text images only
    summary, neg_summary = summarize(df[df["condition"].isin(["clean", "no_text"])])

    # degraded pages (blur, noisy, ...) get their own table
    pv = None
    text_all = df[df["eval_type"] == "text"]
    if text_all["condition"].nunique() > 1:
        by_cond = text_all.groupby(["engine", "mode", "condition"]).agg(
            n_images=("image_id", "count"), cer_mean=("cer", "mean"),
            wer_mean=("wer", "mean"), f1_mean=("token_f1", "mean")).reset_index()
        by_cond.to_csv(out / "summary_by_condition.csv", index=False, encoding="utf-8-sig")
        pv = by_cond.pivot_table(index=["engine", "mode"], columns="condition",
                                 values="cer_mean")
        if "clean" in pv.columns:
            for col in [c for c in pv.columns if c != "clean"]:
                pv[f"{col} (+vs clean)"] = pv[col] - pv["clean"]
        pv.to_csv(out / "cer_by_condition.csv", encoding="utf-8-sig")
        print("\n===== CER BY CONDITION (clean vs degraded) =====")
        print(pv.round(3).to_string())

    # which receipts are hard by themselves (e.g. non-English text)?
    rp = None
    if "receipt" in df.columns and not text_all.empty:
        rp = text_all.pivot_table(index="receipt", columns="engine", values="cer")
        rp.to_csv(out / "cer_by_receipt.csv", encoding="utf-8-sig")

    quality = gold_quality(dataset)
    summary.to_csv(out / "summary_text.csv", index=False, encoding="utf-8-sig")
    neg_summary.to_csv(out / "summary_negatives.csv", index=False, encoding="utf-8-sig")
    if not quality.empty:
        quality.to_csv(out / "gold_quality.csv", index=False, encoding="utf-8-sig")
    text = df[df["eval_type"] == "text"]
    if not text.empty:
        text.pivot_table(index="image_id", columns=["engine", "mode"], values="cer") \
            .to_csv(out / "cer_pivot.csv", encoding="utf-8-sig")
    make_plots(df, summary, neg_summary, out / "plots")
    write_diffs(dataset, df, out / "diffs")
    write_report(dataset, df, summary, neg_summary, quality, info, out / "REPORT.md", pv, rp)
    logger.info("Analysis written to %s", out)
    if not summary.empty:
        print(f"\n===== {dataset}: CLEAN TEXT IMAGES =====")
        print(summary.round(3).to_string(index=False))
    if not neg_summary.empty:
        print(f"\n===== {dataset}: NEGATIVE (NO-TEXT) IMAGES =====")
        print(neg_summary.round(3).to_string(index=False))