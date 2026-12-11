"""Precision / recall of extracted fields and of rumor grouping against hand labels."""
import csv
import random
from itertools import combinations

FIELDS = ["player", "current_club", "destination", "polarity"]
GOLD_COLS = ["gold_player", "gold_current_club", "gold_destination", "gold_polarity", "gold_rumor_id"]


def write_template(articles, path, n=30, seed=410):
    """Random sample of articles with empty gold columns for hand labelling."""
    sample = articles if n <= 0 or n >= len(articles) else random.Random(seed).sample(articles, n)
    sample = sorted(sample, key=lambda a: a["article_id"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["article_id", "date", "outlet", "headline"] + GOLD_COLS)
        for a in sample:
            w.writerow([a["article_id"], a["date"], a["outlet"], a["headline"]] + [""] * len(GOLD_COLS))
    return len(sample)


def _canon(gaz, field, value):
    value = (value or "").strip()
    if field == "player":
        return gaz.canon_player(value)
    if field in ("current_club", "destination"):
        return gaz.canon_club(value)
    return value.lower()


def evaluate(articles, gaz, gold_path):
    by_id = {a["article_id"]: a for a in articles}
    with open(gold_path, encoding="utf-8") as f:
        gold = [g for g in csv.DictReader(f) if any((g.get(c) or "").strip() for c in GOLD_COLS)]
    if not gold:
        raise SystemExit(f"No labelled rows in {gold_path}. Fill in the gold_* columns first.")

    report = {"n_labelled": len(gold), "fields": {}}
    for field in FIELDS:
        tp = n_pred = n_gold = 0
        for g in gold:
            gv = _canon(gaz, field, g[f"gold_{field}"])
            pv = _canon(gaz, field, by_id[g["article_id"]][field])
            if field == "polarity" and not gv:
                gv = "positive"  # blank polarity means a normal (positive) rumor
            n_gold += bool(gv)
            n_pred += bool(pv)
            tp += bool(gv) and gv == pv
        p = tp / n_pred if n_pred else 0.0
        r = tp / n_gold if n_gold else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        report["fields"][field] = {"tp": tp, "predicted": n_pred, "gold": n_gold,
                                   "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}

    # pairwise grouping metric: a pair is "together" if both articles share a rumor id
    ids = [g["article_id"] for g in gold]
    gold_rid = {g["article_id"]: (g["gold_rumor_id"] or "").strip() for g in gold}
    pred_rid = {i: by_id[i]["rumor_id"] for i in ids}
    tp = fp = fn = 0
    for x, y in combinations(ids, 2):
        same_gold = bool(gold_rid[x]) and gold_rid[x] == gold_rid[y]
        same_pred = bool(pred_rid[x]) and pred_rid[x] == pred_rid[y]
        tp += same_gold and same_pred
        fp += same_pred and not same_gold
        fn += same_gold and not same_pred
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    report["grouping"] = {"pairs_tp": tp, "pairs_fp": fp, "pairs_fn": fn,
                          "precision": round(p, 3), "recall": round(r, 3),
                          "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}

    errors = []
    for g in gold:
        a = by_id[g["article_id"]]
        for field in ("player", "current_club", "destination"):
            gv, pv = _canon(gaz, field, g[f"gold_{field}"]), _canon(gaz, field, a[field])
            if gv != pv:
                errors.append((a["article_id"], field, gv or "-", pv or "-", a["headline"]))
    report["errors"] = errors
    return report
