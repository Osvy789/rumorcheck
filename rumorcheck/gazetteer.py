"""Small knowledge base of players and clubs used to normalise entity mentions.

spaCy finds candidate PERSON/ORG spans; the gazetteer links each span to a
canonical name (e.g. "Man Utd", "Red Devils" -> "Manchester United").
"""
import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def fold(text: str) -> str:
    """Lowercase and strip accents so 'Gyökeres' matches 'Gyokeres'."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower().replace("’", "'")


@dataclass
class Mention:
    name: str   # canonical name
    start: int  # char offset in the folded headline
    end: int


class Gazetteer:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.players = {}       # canonical -> home club
        self.player_alias = {}  # folded alias -> canonical
        self.club_alias = {}    # folded alias -> canonical
        with open(data_dir / "players.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["player"]
                self.players[name] = row["club"]
                for alias in [name] + row["aliases"].split("|"):
                    if alias:
                        self.player_alias[fold(alias)] = name
        with open(data_dir / "clubs.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                for alias in [row["club"]] + row["aliases"].split("|"):
                    if alias:
                        self.club_alias[fold(alias)] = row["club"]
        self._player_re = self._compile(self.player_alias)
        self._club_re = self._compile(self.club_alias)

    @staticmethod
    def _compile(aliases):
        # longest alias first so "Manchester United" beats "Manchester"
        alts = sorted(aliases, key=len, reverse=True)
        return re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a in alts) + r")(?!\w)")

    def find_players(self, text: str):
        t = fold(text)
        return [Mention(self.player_alias[m.group(1)], m.start(), m.end())
                for m in self._player_re.finditer(t)]

    def find_clubs(self, text: str):
        t = fold(text)
        return [Mention(self.club_alias[m.group(1)], m.start(), m.end())
                for m in self._club_re.finditer(t)]

    def canon_player(self, name: str) -> str:
        if not name:
            return ""
        hits = self.find_players(name)
        return hits[0].name if hits else name.strip()

    def canon_club(self, name: str) -> str:
        if not name:
            return ""
        hits = self.find_clubs(name)
        return hits[0].name if hits else name.strip()
