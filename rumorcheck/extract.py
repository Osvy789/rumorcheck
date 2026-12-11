"""Information extraction from rumor headlines.

Fields: player, current club, rumored destination, polarity, reporter.
spaCy NER proposes PERSON spans (player / reporter); the gazetteer links
mentions to canonical names; hand-written pattern rules decide which club
is the selling club and which is the destination.
"""
import re

from .gazetteer import Gazetteer, fold

try:
    import spacy
    try:
        _NLP = spacy.load("en_core_web_sm")
    except OSError:
        _NLP = None
except ImportError:
    _NLP = None

# words after a club that mark it as the player's CURRENT club ("Newcastle star")
CURRENT_AFTER = re.compile(
    r"^\W*(star|striker|forward|winger|defender|midfielder|captain|playmaker|attacker|"
    r"talisman|ace|reject|rejects|rejected|turn down|turns down|demand|demands|value|"
    r"set|chief|boss)\b")
# words before a club that mark it as the DESTINATION ("move to Arsenal")
DEST_BEFORE = re.compile(
    r"\b(to|join|joins|joining|signs for|sign for|switch to|move to|in favor of|in favour of)\W*$")
# verbs after a club that make it the acting (buying) club ("Liverpool agree ...")
DEST_AFTER = re.compile(
    r"^\W*(agree|agrees|make|makes|made|submit|submits|complete|completes|sign|signs|"
    r"hijack|hold|holds|open|opens|launch|launches|outbid|prepare|plotting|close|"
    r"in talks|in 'concrete talks'|reach|reaches|table|ready|see|sees|fail|interferes|"
    r"playing|bid|offer|go for|to rival|to sign|to pull|confirm|link|have|send|"
    r"negotiating|'ready|'agree|'prepare|'agree deal')")
# rejecting a club ("turns down Bayern", "snubs Spurs")
REJECT_BEFORE = re.compile(r"\b(turns down|turn down|rejects|reject|snubs|snub|shuns)\W*$")
TARGET_AFTER = re.compile(r"^\W*target\b")
NEGATIVE_CUES = re.compile(
    r"\b(collapses|collapsed|falls apart|fall through|falls through|pull plug|pull the plug|"
    r"move off|deal off|is off)\b")
REPORTER_SUFFIX = re.compile(r"[-–]\s*([A-Z][\w'.]+(?:\s[A-Z][\w'.]+)+)\s*$")


class Extractor:
    def __init__(self, gaz: Gazetteer, known_reporters=()):
        self.gaz = gaz
        self.known_reporters = {fold(r): r for r in known_reporters if r}
        self.use_spacy = _NLP is not None

    # ---------------------------------------------------------------- player
    def _player(self, headline):
        """Candidates come from spaCy entity spans and gazetteer patterns; the
        earliest mention wins (headlines name their subject first)."""
        cands = {}
        if self.use_spacy:
            for ent in _NLP(headline).ents:
                if ent.label_ in ("PERSON", "ORG", "NORP", "GPE"):
                    for h in self.gaz.find_players(ent.text):
                        cands.setdefault(h.name, (ent.start_char + h.start, "spacy"))
        for h in self.gaz.find_players(headline):
            pos, method = cands.get(h.name, (h.start, "pattern"))
            cands[h.name] = (min(pos, h.start), method)
        if not cands:
            return "", ""
        name, (_, method) = min(cands.items(), key=lambda kv: kv[1][0])
        return name, method

    # -------------------------------------------------------------- reporter
    def _reporter(self, headline):
        m = REPORTER_SUFFIX.search(headline)
        if m and fold(m.group(1)) in self.known_reporters:
            return self.known_reporters[fold(m.group(1))]
        t = fold(headline)
        for key, name in self.known_reporters.items():
            # only full names: one-word sources ("Record", "PA") collide with ordinary words
            if " " in key and re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", t):
                return name
        if self.use_spacy:
            for ent in _NLP(headline).ents:
                if ent.label_ == "PERSON" and fold(ent.text) in self.known_reporters:
                    return self.known_reporters[fold(ent.text)]
        return ""

    # ----------------------------------------------------------------- clubs
    def _clubs(self, headline, player):
        t = fold(headline)
        mentions = self.gaz.find_clubs(headline)
        player_spans = [(m.start, m.end) for m in self.gaz.find_players(headline)]
        current = ""
        scored = []
        for i, m in enumerate(mentions):
            before, after = t[:m.start], t[m.end:]
            is_current = bool(CURRENT_AFTER.search(after))
            # "Newcastle's Alexander Isak" / "Leipzig's Benjamin Sesko"
            if re.match(r"^'s\s", after) and any(0 <= s - m.end <= 4 for s, _ in player_spans):
                is_current = True
            if re.search(r"\bfrom\W*$", before):
                is_current = True
            # "Liverpool agree deal with Bayer Leverkusen": counterpart of an earlier club
            if i > 0 and re.search(r"\b(agree\w*|deal|agreement|negotiat\w*|talks)\b[^.]{0,40}\bwith\W*$", before):
                is_current = True
            if is_current and not current:
                current = m.name
                continue
            score = 0
            if DEST_BEFORE.search(before):
                score += 3
            if DEST_AFTER.search(after):
                score += 2
            if TARGET_AFTER.search(after):
                score -= 2
            # "turns down Bayern" rejects the club; "reject Liverpool bid" rejects an offer
            rejected = bool(REJECT_BEFORE.search(before)) and not re.match(r"^\W*('s\s)?(bid|offer)", after)
            if rejected:
                score -= 3
            scored.append((score, i, m.name, rejected))

        # entity linking: the player's known club is never the destination
        home = self.gaz.players.get(player, "")
        if not current and home and any(m.name == home for m in mentions):
            current = home
        scored = [s for s in scored if s[2] != current and s[2] != home]
        if not scored:
            return current, "", False
        best = max(scored, key=lambda s: (s[0], -s[1]))
        # if every candidate was rejected, report the rejected club as a negative rumor
        return current, best[2], best[3]

    # ------------------------------------------------------------------ main
    def extract(self, headline: str) -> dict:
        player, method = self._player(headline)
        current, dest, rejected = self._clubs(headline, player)
        negative = rejected or bool(NEGATIVE_CUES.search(fold(headline)))
        return {
            "player": player,
            "player_method": method,
            "current_club": current,
            "destination": dest,
            "polarity": "negative" if negative else "positive",
            "reporter_in_text": self._reporter(headline),
        }
