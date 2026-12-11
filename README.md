# RumorCheck: Tracking and Scoring the Accuracy of Soccer Transfer Rumors

CS410 Text Information Systems, Fall 2026, UIUC. Course project by Oswaldo Gutierrez (NetID: ogg4). Solo project; Oswaldo is the coordinator.

RumorCheck takes transfer-rumor headlines from the **Summer 2025** window and turns them into a record you can search, ranked by credibility. For each article it:

1. **extracts** the player, his current club, the rumored destination, the outlet and reporter, and the date. It uses spaCy NER plus pattern rules.
2. **groups** articles that describe the same rumor (same player and same destination). It does this by entity matching, then uses TF-IDF text similarity for headlines whose destination could not be extracted. The earliest article in each group is marked as the original report.
3. **labels** each rumor TRUE or FALSE by checking it against the completed transfers.
4. **scores** every outlet and every reporter on accuracy and on how early their correct reports came.
5. **searches**:
   - look up a player to see all his rumors, ranked by source credibility
   - look up an outlet or reporter to see their track record
6. **evaluates** extraction and grouping with precision and recall against a small hand-labeled sample.

---

## 1. Installation

Requires Python 3.9 or newer.

```bash
git clone <this repo>
cd rumorcheck
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

If the spaCy model is missing, the program still runs. It falls back to gazetteer and pattern matching only, and `build` prints which backend it used.

## 2. Usage

Run every command from the repository root.

| Command | What it does |
|---|---|
| `python -m rumorcheck build` | Runs the full pipeline and writes CSVs to `output/` |
| `python -m rumorcheck player "Isak"` | Shows all rumors about a player, ranked by source credibility |
| `python -m rumorcheck source "Ornstein"` | Shows the track record of a reporter or outlet (substring match) |
| `python -m rumorcheck top reporters` / `top outlets` | Leaderboard by credibility |
| `python -m rumorcheck gold-template --out data/gold_labels.csv -n 30` | Writes a random sample to hand-label |
| `python -m rumorcheck evaluate data/gold_labels.csv --errors` | Precision and recall of the extracted fields and of the grouping |

Global option: `--data <folder>` points to a different data folder with the same four CSV files.

### Example

```
$ python -m rumorcheck player sesko
Benjamin Sesko  (actual move: Manchester United)
Rumors ranked by average source credibility (sources scored on other players):

[R04] Benjamin Sesko -> Manchester United  TRUE   credibility=0.67  articles=2
      first reported 2025-08-05 by The Journal (PA)
      ...
[R03] Benjamin Sesko -> Arsenal            FALSE  credibility=0.50  articles=7
      first reported 2025-05-23 by FootballTransfers (Tom Weber)
      ...
```

### Output files (`output/`)

- `articles_extracted.csv`: one row per article, with the extracted fields, polarity, rumor id, whether it was grouped by entities or by similarity, whether it is the original report, whether it was correct, and the lead time in days.
- `rumor_groups.csv`: one row per rumor (player → destination), with its TRUE/FALSE label, the actual move, the number of articles, and the original report.
- `outlet_scores.csv`, `reporter_scores.csv`: reports, correct, accuracy, credibility, average lead days, and first-to-report count.

## 3. Data (`data/`)

| File | Contents |
|---|---|
| `rumors.csv` | 77 real headlines (`date,outlet,reporter,headline,url`) about 10 players, May–Sept 2025 |
| `transfers.csv` | Real completed transfers (`player,from_club,to_club,date`) |
| `players.csv` | Player gazetteer: canonical name, aliases, club at the start of the window |
| `clubs.csv` | Club gazetteer: canonical name and aliases ("Man Utd", "Red Devils", "Gunners", …) |
| `gold_labels.csv` | Blank hand-labeling template (30 sampled articles) |

The 10 players were chosen to include both rumors that came true and rumors that never happened:

- **Came true:**
  - Wirtz → Liverpool
  - Gyökeres → Arsenal
  - Isak → Liverpool
  - Mbeumo → Man Utd
  - Ekitike → Liverpool
  - Šeško → Man Utd
  - Eze → Arsenal
- **Never happened:**
  - Wirtz → Bayern
  - Gyökeres → Man Utd
  - Isak → Al Hilal
  - Mbeumo → Tottenham
  - Ekitike → Newcastle
  - Šeško → Arsenal and → Newcastle
  - Eze → Tottenham
  - Nico Williams → Barcelona (he renewed with Athletic)
  - Rodrygo → Arsenal (he stayed at Madrid)
  - Guéhi → Liverpool (the deal collapsed on deadline day)

Collection notes:

- Headlines were collected by web search. Every row has its source URL.
- `outlet` is the publication.
- `reporter` is the journalist the article credits with the information, such as Fabrizio Romano, David Ornstein or Florian Plettenberg. If no journalist is credited, it is the byline or wire service, and it is blank if neither is known.
- Dates are publication dates.

## 4. How it is implemented

```
rumorcheck/
  gazetteer.py   player/club knowledge base, accent-insensitive alias matching
  extract.py     NER + pattern rules  -> player, current club, destination, polarity, reporter
  pipeline.py    grouping, truth labels, source scoring, CSV output
  evaluate.py    gold template + precision/recall (fields and pairwise grouping)
  cli.py         argparse command-line interface
```

### 4.1 Extraction (`extract.py`)

- **Player.** spaCy (`en_core_web_sm`) proposes entity spans. Each span is linked to a canonical player through the gazetteer (e.g. "Šeško" → Benjamin Sesko). A regex over all aliases catches names that spaCy misses. If several players are mentioned, the earliest mention wins, because headlines name their subject first.
- **Clubs.** All club aliases are matched longest-first, so "Manchester United" beats "Manchester". Rules then label each mention:
  - *Current club* when the mention is:
    - followed by a role or seller word ("Newcastle **star**", "Brentford **reject**", "Frankfurt **demand**")
    - possessive before the player ("**Leipzig's** Benjamin Sesko")
    - preceded by "from"
    - the counterpart of a deal ("agree deal **with** Bayer Leverkusen")
  - As a last resort, the player's known club is linked when it is mentioned.
  - *Destination* is scored for each remaining club:
    - +3 when preceded by "to / join / signs for / in favor of"
    - +2 when followed by a buying verb ("agree, make, submit, complete, hijack, bid, in talks …")
    - −2 when followed by "target" ("Man City target")
    - −3 when the club is rejected ("turns down Bayern", "snubs Spurs")
  - The highest score wins, and ties go to the earliest mention.
- **Polarity.** A headline is *negative* when it says the move is off ("collapses", "falls apart", "pull plug") or the player rejects the destination ("rejects Manchester United move"). A negative report counts as correct when the move did **not** happen.
- **Reporter.** A known journalist's full name inside the headline ("… - Fabrizio Romano") is used when present. Otherwise the `reporter` column is used.

### 4.2 Grouping (`pipeline.group_articles`)

1. **Entity matching:** articles with the same (player, destination) form one rumor.
2. **Text similarity:** an article whose destination could not be extracted is attached to the most similar rumor about the same player. Similarity is TF-IDF cosine against each group's concatenated headlines, with a threshold of 0.15. For example, "First United bid for Ekitike is rejected" is attached to Ekitike → Newcastle.
3. The earliest positive article in each group is the **original report**.

### 4.3 Truth labels and scores

- A rumor is TRUE if `transfers.csv` records that player moving to that destination; otherwise it is FALSE.
- Each article is *correct* if its polarity agrees with the outcome.
- For each outlet and each reporter, the program computes:
  - `accuracy = correct / reports`
  - `credibility = (correct + 1) / (reports + 2)`: a Laplace-smoothed accuracy, so one lucky report does not beat 6 out of 7
  - `avg_lead_days`: the average number of days before the official announcement at which the source's correct reports appeared, a measure of how early the source was
  - `first_correct_reports`: the number of true rumors the source broke first
- **Player search** ranks a player's rumors by the average credibility of their sources. To avoid circularity, the sources are scored only on *other* players' rumors (leave-one-player-out). A source never seen before gets a prior of 0.5.

### 4.4 Evaluation (`evaluate.py`)

1. Run `gold-template` to get a random sample (seed 410) with empty `gold_*` columns.
2. Label each row by hand:
   - `gold_player`
   - `gold_current_club`: only if the headline names it
   - `gold_destination`
   - `gold_polarity`: `positive` or `negative`; blank means positive
   - `gold_rumor_id`: any id, for example `Isak-Liverpool`, shared by articles about the same rumor

   Alias spellings are fine ("Man Utd" = "Manchester United").
3. Run `evaluate`. It reports:
   - **For each field:**
     - precision = correct predictions / non-empty predictions
     - recall = correct predictions / non-empty gold labels
     - F1
   - **Grouping:** pairwise precision and recall over all article pairs in the sample. A pair is positive when both articles have the same rumor id.

## 5. Limitations

- Extraction uses headlines only. Headlines that never name the destination are left unassigned unless the similarity step can attach them. Examples are "Florian Wirtz makes FINAL transfer decision" and "United" when it means Newcastle United.
- The gazetteer covers only the 10 players and the clubs in this dataset. Adding a player means adding one row to `players.csv`.
- Some headlines mention two suitors ("Man Utd interferes in Arsenal's move"). The rules pick one destination per article.
- Credibility is retrospective. It measures track record on this window, not a prediction.
- The sample is small (77 articles, 18 rumors), so the leaderboards are illustrative.
