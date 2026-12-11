"""Command-line interface: build, player search, source search, evaluation."""
import argparse
import sys
from pathlib import Path

from .evaluate import evaluate, write_template
from .gazetteer import DATA_DIR, fold
from .pipeline import run, score_sources, write_outputs


def _match(query, names):
    q = fold(query)
    return [n for n in names if q in fold(n)]


def cmd_build(res, args):
    write_outputs(res, Path(args.out))
    arts, rumors = res["articles"], res["rumors"]
    grouped = sum(1 for a in arts if a["rumor_id"])
    print(f"NER backend: {'spaCy en_core_web_sm' if res['spacy'] else 'gazetteer/patterns only (spaCy model not found)'}")
    print(f"{len(arts)} articles -> {len(rumors)} rumors ({grouped} articles grouped, "
          f"{len(arts) - grouped} unassigned)")
    print(f"{sum(r['happened'] for r in rumors)} rumors came true, "
          f"{sum(not r['happened'] for r in rumors)} did not")
    print(f"Wrote outputs to {args.out}/")


def cmd_player(res, args):
    gaz = res["gaz"]
    names = _match(args.name, gaz.players) or [gaz.canon_player(args.name)]
    player = names[0]
    rumors = [r for r in res["rumors"] if r["player"] == player]
    if not rumors:
        print(f"No rumors found for '{args.name}'.")
        return
    # sources are scored on OTHER players' rumors so the ranking is not circular
    outlet = score_sources(res["articles"], "outlet", exclude_player=player)
    reporter = score_sources(res["articles"], "reporter_final", exclude_player=player)

    def cred(a):
        vals = [s[k]["credibility"] for s, k in ((outlet, a["outlet"]), (reporter, a["reporter_final"]))
                if k in s]
        return max(vals) if vals else 0.5  # unknown source = prior 0.5

    for r in rumors:
        r["_cred"] = sum(cred(a) for a in r["articles"]) / len(r["articles"])
    print(f"\n{player}  (actual move: {rumors[0]['actual']})")
    print("Rumors ranked by average source credibility (sources scored on other players):\n")
    for r in sorted(rumors, key=lambda r: -r["_cred"]):
        o = r["original"]
        print(f"[{r['rumor_id']}] {player} -> {r['destination']:<18} "
              f"{'TRUE ' if r['happened'] else 'FALSE'}  credibility={r['_cred']:.2f}  "
              f"articles={len(r['articles'])}")
        print(f"      first reported {o['date']} by {o['outlet']}"
              + (f" ({o['reporter_final']})" if o['reporter_final'] else ""))
        for a in sorted(r["articles"], key=lambda a: -cred(a)):
            tag = "neg" if a["polarity"] == "negative" else "   "
            print(f"      {a['date']}  {cred(a):.2f} {tag} {a['outlet']}: {a['headline'][:80]}")
        print()


def cmd_source(res, args):
    outlet = score_sources(res["articles"], "outlet")
    reporter = score_sources(res["articles"], "reporter_final")
    hits = [("outlet", n) for n in _match(args.name, outlet)] + \
           [("reporter", n) for n in _match(args.name, reporter)]
    if not hits:
        print(f"No outlet or reporter matching '{args.name}'.")
        return
    for kind, name in hits:
        s = (outlet if kind == "outlet" else reporter)[name]
        field = "outlet" if kind == "outlet" else "reporter_final"
        print(f"\n{name} ({kind})")
        print(f"  reports={s['reports']}  correct={s['correct']}  accuracy={s['accuracy']:.0%}  "
              f"credibility={s['credibility']:.2f}  avg lead (days before official)={s['avg_lead_days'] or '-'}  "
              f"first-to-report (correct)={s['first_correct_reports']}")
        for a in sorted((a for a in res["articles"] if a[field] == name and a["rumor_id"]),
                        key=lambda a: a["date"]):
            mark = "✓" if a["correct"] else "✗"
            print(f"  {mark} {a['date']}  {a['player']} -> {a['destination'] or '?'}"
                  f"{' (neg)' if a['polarity'] == 'negative' else ''}: {a['headline'][:70]}")


def cmd_top(res, args):
    field = "outlet" if args.kind == "outlets" else "reporter_final"
    scores = sorted(score_sources(res["articles"], field).values(),
                    key=lambda s: (-s["credibility"], -s["reports"]))
    print(f"{'source':<24}{'reports':>8}{'acc':>7}{'cred':>7}{'lead':>7}")
    for s in scores[: args.n]:
        print(f"{s['source'][:23]:<24}{s['reports']:>8}{s['accuracy']:>7.0%}{s['credibility']:>7.2f}"
              f"{str(s['avg_lead_days']):>7}")


def cmd_template(res, args):
    n = write_template(res["articles"], args.out, n=args.n, seed=args.seed)
    print(f"Wrote {n} rows to {args.out}. Fill in the gold_* columns, then run:\n"
          f"  python -m rumorcheck evaluate {args.out}")


def cmd_evaluate(res, args):
    rep = evaluate(res["articles"], res["gaz"], args.gold)
    print(f"Labelled articles: {rep['n_labelled']}\n")
    print(f"{'field':<14}{'precision':>10}{'recall':>8}{'f1':>7}   (tp/pred/gold)")
    for f, m in rep["fields"].items():
        print(f"{f:<14}{m['precision']:>10.2f}{m['recall']:>8.2f}{m['f1']:>7.2f}   "
              f"({m['tp']}/{m['predicted']}/{m['gold']})")
    g = rep["grouping"]
    print(f"{'grouping':<14}{g['precision']:>10.2f}{g['recall']:>8.2f}{g['f1']:>7.2f}   "
          f"(pairs tp={g['pairs_tp']} fp={g['pairs_fp']} fn={g['pairs_fn']})")
    if args.errors and rep["errors"]:
        print("\nErrors (id, field, gold, predicted):")
        for e in rep["errors"]:
            print(f"  {e[0]} {e[1]:<13} gold={e[2]:<20} pred={e[3]:<20} {e[4][:60]}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="rumorcheck",
                                description="Track and score Summer 2025 soccer transfer rumors.")
    p.add_argument("--data", default=str(DATA_DIR), help="folder with rumors.csv, transfers.csv, players.csv, clubs.csv")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="run extraction, grouping, labelling and scoring; write CSVs")
    b.add_argument("--out", default="output")
    pl = sub.add_parser("player", help="all rumors about a player, ranked by source credibility")
    pl.add_argument("name")
    so = sub.add_parser("source", help="track record of an outlet or reporter")
    so.add_argument("name")
    t = sub.add_parser("top", help="leaderboard of outlets or reporters")
    t.add_argument("kind", choices=["outlets", "reporters"])
    t.add_argument("-n", type=int, default=15)
    gt = sub.add_parser("gold-template", help="write a CSV sample to hand-label")
    gt.add_argument("--out", default="gold_labels.csv")
    gt.add_argument("-n", type=int, default=30, help="sample size (0 = all articles)")
    gt.add_argument("--seed", type=int, default=410)
    ev = sub.add_parser("evaluate", help="precision/recall against a hand-labelled gold file")
    ev.add_argument("gold")
    ev.add_argument("--errors", action="store_true", help="list individual extraction errors")
    args = p.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run(Path(args.data))
    {"build": cmd_build, "player": cmd_player, "source": cmd_source, "top": cmd_top,
     "gold-template": cmd_template, "evaluate": cmd_evaluate}[args.cmd](res, args)
