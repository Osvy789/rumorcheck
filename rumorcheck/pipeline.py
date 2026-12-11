"""Grouping, truth labelling and source scoring."""
import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .extract import Extractor
from .gazetteer import DATA_DIR, Gazetteer

SIM_THRESHOLD = 0.15  # min TF-IDF cosine to attach a no-destination article to a rumor


def _d(s):
    return date.fromisoformat(s)


def load_articles(path=DATA_DIR / "rumors.csv"):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows, 1):
        r["article_id"] = f"A{i:03d}"
    return rows


def load_transfers(gaz, path=DATA_DIR / "transfers.csv"):
    with open(path, encoding="utf-8") as f:
        return {gaz.canon_player(r["player"]): {**r, "to_club": gaz.canon_club(r["to_club"])}
                for r in csv.DictReader(f)}


# ------------------------------------------------------------------ extraction
def extract_all(articles, gaz):
    ex = Extractor(gaz, known_reporters={a["reporter"] for a in articles})
    for a in articles:
        a.update(ex.extract(a["headline"]))
        # reporter: the name in the headline if present, else the byline/source column
        a["reporter_final"] = a["reporter_in_text"] or a["reporter"]
    return articles, ex.use_spacy


# -------------------------------------------------------------------- grouping
def group_articles(articles):
    """Group by (player, destination); attach destination-less articles by text similarity."""
    groups = defaultdict(list)
    leftovers = []
    for a in articles:
        if a["player"] and a["destination"]:
            groups[(a["player"], a["destination"])].append(a)
        else:
            leftovers.append(a)

    keys = list(groups)
    if keys and leftovers:
        docs = [" ".join(x["headline"] for x in groups[k]) for k in keys]
        vec = TfidfVectorizer(stop_words="english").fit(docs + [a["headline"] for a in leftovers])
        G = vec.transform(docs)
        for a in leftovers:
            cands = [j for j, k in enumerate(keys) if not a["player"] or k[0] == a["player"]]
            if not cands:
                continue
            sims = cosine_similarity(vec.transform([a["headline"]]), G[cands])[0]
            j = sims.argmax()
            if sims[j] >= SIM_THRESHOLD:
                a["grouped_by"] = "similarity"
                groups[keys[cands[j]]].append(a)

    rumors = []
    for n, (key, arts) in enumerate(sorted(groups.items(), key=lambda kv: kv[0]), 1):
        rid = f"R{n:02d}"
        arts.sort(key=lambda a: (a["date"], a["article_id"]))
        positives = [a for a in arts if a["polarity"] == "positive"] or arts
        original = positives[0]
        for a in arts:
            a["rumor_id"] = rid
            a.setdefault("grouped_by", "entities")
            a["is_original"] = a is original
        rumors.append({"rumor_id": rid, "player": key[0], "destination": key[1],
                       "articles": arts, "original": original})
    for a in articles:
        a.setdefault("rumor_id", "")
        a.setdefault("grouped_by", "")
        a.setdefault("is_original", False)
    return rumors


# -------------------------------------------------------------------- labelling
def label_rumors(rumors, transfers):
    for r in rumors:
        t = transfers.get(r["player"])
        r["happened"] = bool(t and t["to_club"] == r["destination"])
        r["actual"] = t["to_club"] if t else "(stayed)"
        r["transfer_date"] = t["date"] if r["happened"] else ""
        for a in r["articles"]:
            # a positive report is right if the move happened; a negative one if it didn't
            a["correct"] = r["happened"] == (a["polarity"] == "positive")
            a["lead_days"] = ((_d(r["transfer_date"]) - _d(a["date"])).days
                              if r["happened"] and a["polarity"] == "positive" else "")
    return rumors


# ---------------------------------------------------------------------- scoring
def score_sources(articles, field, exclude_player=None):
    """Accuracy and earliness per outlet or reporter.

    credibility = Laplace-smoothed accuracy (correct+1)/(n+2), so a source with
    one lucky report does not outrank one with 10/11.
    exclude_player lets a player search score sources on *other* players only
    (avoids grading a source with the very rumor being ranked).
    """
    stats = defaultdict(lambda: {"n": 0, "correct": 0, "leads": [], "first": 0})
    for a in articles:
        if not a["rumor_id"] or not a[field]:
            continue
        if exclude_player and a["player"] == exclude_player:
            continue
        s = stats[a[field]]
        s["n"] += 1
        s["correct"] += int(a["correct"])
        if a["lead_days"] != "":
            s["leads"].append(a["lead_days"])
        if a["is_original"] and a["correct"]:
            s["first"] += 1
    out = {}
    for name, s in stats.items():
        out[name] = {
            "source": name, "reports": s["n"], "correct": s["correct"],
            "accuracy": round(s["correct"] / s["n"], 3),
            "credibility": round((s["correct"] + 1) / (s["n"] + 2), 3),
            "avg_lead_days": round(sum(s["leads"]) / len(s["leads"]), 1) if s["leads"] else "",
            "first_correct_reports": s["first"],
        }
    return out


def run(data_dir: Path = DATA_DIR):
    gaz = Gazetteer(data_dir)
    articles = load_articles(data_dir / "rumors.csv")
    articles, used_spacy = extract_all(articles, gaz)
    rumors = group_articles(articles)
    label_rumors(rumors, load_transfers(gaz, data_dir / "transfers.csv"))
    return {"gaz": gaz, "articles": articles, "rumors": rumors, "spacy": used_spacy}


def write_outputs(res, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["article_id", "date", "outlet", "reporter_final", "headline", "player",
            "current_club", "destination", "polarity", "rumor_id", "grouped_by",
            "is_original", "correct", "lead_days"]
    with open(out_dir / "articles_extracted.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(res["articles"])
    with open(out_dir / "rumor_groups.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rumor_id", "player", "destination", "label", "actual_move", "n_articles",
                    "original_date", "original_outlet", "original_reporter"])
        for r in res["rumors"]:
            o = r["original"]
            w.writerow([r["rumor_id"], r["player"], r["destination"],
                        "TRUE" if r["happened"] else "FALSE", r["actual"], len(r["articles"]),
                        o["date"], o["outlet"], o["reporter_final"]])
    for field, name in (("outlet", "outlet_scores.csv"), ("reporter_final", "reporter_scores.csv")):
        scores = sorted(score_sources(res["articles"], field).values(),
                        key=lambda s: (-s["credibility"], -s["reports"]))
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(scores[0]))
            w.writeheader()
            w.writerows(scores)
