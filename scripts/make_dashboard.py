"""Writes the Grafana dashboard, monitoring/grafana/dashboards/training.json.

Grafana's JSON is long and repetitive, so the panels are described here and
the JSON is generated: edit this file, run it, and commit both.

    python3 scripts/make_dashboard.py

Grafana loads the JSON when it starts (restart it to see changes:
`docker compose restart grafana`). Every query reads Prometheus, which scrapes
the coordinator; the metric names are documented in
coordinator/internal/metrics (coordinator_*), sts2/metrics.py (sts_*) and
run_learner.py (learner_*).
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "monitoring/grafana/dashboards/training.json"
DATASOURCE = {"type": "prometheus", "uid": "prometheus"}

# Smoothing window for the rate-based curves, picked from a dropdown on the dashboard.
W = "$smoothing"
# Runs that really ended (host errors are left out of the sums in sts2/metrics.py).
RUNS = 'sts_episodes_total{outcome!="host_error"}'
VERSION = ("max(coordinator_weights_version)", "version")
# Lines join across gaps up to this long (a missed scrape), not across a stop
# of training: that is left blank instead of a straight line over the hours.
SPAN_GAPS_MS = 5 * 60 * 1000
# A share or mean is only drawn when its window holds at least this many runs.
# Around a stop or restart the window holds a handful, and one lucky run
# would swing the line to 0% or 80%.
MIN_RUNS = 20


class Layout:
    """Places panels left to right in rows of 24 columns, the way Grafana measures width."""

    def __init__(self):
        self.panels, self.x, self.y, self.row_height, self.next_id = [], 0, 0, 0, 1

    def _id(self):
        self.next_id += 1
        return self.next_id - 1

    def section(self, title):
        self.newline()
        self.panels.append({"id": self._id(), "type": "row", "title": title, "collapsed": False,
                            "gridPos": {"x": 0, "y": self.y, "w": 24, "h": 1}, "panels": []})
        self.y += 1

    def newline(self):
        self.x, self.y, self.row_height = 0, self.y + self.row_height, 0

    def add(self, panel, w, h):
        if self.x + w > 24:
            self.newline()
        panel["id"] = self._id()
        panel["gridPos"] = {"x": self.x, "y": self.y, "w": w, "h": h}
        self.panels.append(panel)
        self.x += w
        self.row_height = max(self.row_height, h)


def targets(queries, instant=False):
    return [{"refId": chr(65 + i), "datasource": DATASOURCE, "expr": expr, "legendFormat": legend,
             **({"instant": True, "range": False} if instant else {})}
            for i, (expr, legend) in enumerate(queries)]


def stat(title, description, queries, unit="short", decimals=0, thresholds=None, text_mode="value"):
    defaults = {"unit": unit, "decimals": decimals}
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
    return {"type": "stat", "title": title, "description": description, "datasource": DATASOURCE,
            "targets": targets(queries), "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": "background" if thresholds else "none", "graphMode": "none",
                        "textMode": text_mode}}


def timeseries(title, description, queries, unit="short", version_line=False, min_zero=False, right=()):
    """A graph over time. version_line adds the policy version on a right-hand axis;
    right names other series to put on the right-hand axis."""
    if version_line:
        queries = [*queries, VERSION]
        right = (*right, "version")
    overrides = [{"matcher": {"id": "byName", "options": name},
                  "properties": [{"id": "custom.axisPlacement", "value": "right"},
                                 *([{"id": "unit", "value": "none"}, {"id": "decimals", "value": 0},
                                    {"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [6, 4]}},
                                    {"id": "color", "value": {"mode": "fixed", "fixedColor": "gray"}}]
                                   if name == "version" else [{"id": "unit", "value": "short"}])]}
                 for name in right]
    overrides.append({"matcher": {"id": "byName", "options": "all"},  # the overall line stands out
                      "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "white"}},
                                     {"id": "custom.lineWidth", "value": 3}]})
    defaults = {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 0, "showPoints": "never",
                                         "spanNulls": SPAN_GAPS_MS}}
    if min_zero:
        defaults["min"] = 0
    if unit == "percentunit":
        # With every value 0 Grafana's default axis is 0-100, shown as 0-10000%;
        # this starts it at 0-10%, and it grows with the data.
        defaults["custom"]["axisSoftMax"] = 0.1
    return {"type": "timeseries", "title": title, "description": description, "datasource": DATASOURCE,
            "targets": targets(queries), "fieldConfig": {"defaults": defaults, "overrides": overrides},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}}}


def against_version(title, description, query, legend, unit="short"):
    """query plotted against the policy version instead of time (a Trend panel).

    Both are sampled at the same moments and joined on time, then grouped by
    version: one point per version, the mean over the time it was playing.
    A Trend panel needs its x axis in ascending order, hence the sort. Version 0
    (the moment after a coordinator restart, before the learner republishes) is
    left out by the query.
    """
    return {"type": "trend", "title": title, "description": description, "datasource": DATASOURCE,
            "targets": targets([("max(coordinator_weights_version) > 0", "version"), (query, legend)]),
            "transformations": [
                {"id": "joinByField", "options": {"byField": "Time", "mode": "inner"}},
                {"id": "groupBy", "options": {"fields": {
                    "version": {"aggregations": [], "operation": "groupby"},
                    legend: {"aggregations": ["mean"], "operation": "aggregate"}}}},
                {"id": "sortBy", "options": {"sort": [{"field": "version", "desc": False}]}},
            ],
            "fieldConfig": {"defaults": {"unit": unit, "custom": {
                                "lineWidth": 2, "showPoints": "never", "spanNulls": SPAN_GAPS_MS,
                                **({"axisSoftMax": 0.1} if unit == "percentunit" else {})}},
                            "overrides": [{"matcher": {"id": "byName", "options": "version"},
                                           "properties": [{"id": "unit", "value": "none"},
                                                          {"id": "decimals", "value": 0}]}]},
            "options": {"xField": "version", "legend": {"showLegend": False},
                        "tooltip": {"mode": "single"}}}


def bars(title, description, queries, unit="short", decimals=1, sort=True):
    """Horizontal bars, one per series, for totals over the selected time range."""
    panel = {"type": "bargauge", "title": title, "description": description, "datasource": DATASOURCE,
             "targets": targets(queries, instant=True),
             "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals, "min": 0,
                                          "color": {"mode": "continuous-BlYlRd"}}, "overrides": []},
             "options": {"orientation": "horizontal", "displayMode": "gradient", "showUnfilled": True,
                         "valueMode": "color", "namePlacement": "left",
                         "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}}
    if sort:
        panel["transformations"] = [{"id": "sortBy", "options": {"sort": [{"field": "Value", "desc": True}]}}]
    return panel


def character_table(title, description, columns):
    """One row per character, one column per query, over the selected time range.

    columns: (header, instant query by character, unit). Each query comes back
    as its own table of (character, value); "merge" joins them on character.
    """
    queries = [(query, "") for _, query, _ in columns]
    names = {f"Value #{chr(65 + i)}": header for i, (header, _, _) in enumerate(columns)}
    return {"type": "table", "title": title, "description": description, "datasource": DATASOURCE,
            "targets": [{**t, "format": "table"} for t in targets(queries, instant=True)],
            "transformations": [
                {"id": "merge", "options": {}},
                {"id": "organize", "options": {"excludeByName": {"Time": True}, "renameByName": names,
                                               "indexByName": {"character": 0, **{
                                                   name: i + 1 for i, name in enumerate(names)}}}},
            ],
            "fieldConfig": {"defaults": {}, "overrides": [
                {"matcher": {"id": "byName", "options": header},
                 "properties": [{"id": "unit", "value": unit},
                                {"id": "decimals", "value": 2 if unit == "percentunit" else 0}]}
                for header, _, unit in columns]},
            "options": {"showHeader": True, "cellHeight": "sm",
                        "sortBy": [{"displayName": columns[-1][0], "desc": True}]}}


def heatmap(title, description, query):
    """Prometheus histogram buckets over time: each cell is how many runs ended in that bucket."""
    return {"type": "heatmap", "title": title, "description": description, "datasource": DATASOURCE,
            "targets": [{**t, "format": "heatmap"} for t in targets([(query, "{{le}}")])],
            "options": {"calculate": False, "yAxis": {"unit": "short", "axisLabel": "floors climbed"},
                        "rowsFrame": {"layout": "le"}, "color": {"scheme": "Turbo", "mode": "scheme"},
                        "cellGap": 0, "tooltip": {"mode": "single", "yHistogram": True}},
            "fieldConfig": {"defaults": {}, "overrides": []}}


def card_table(title, description):
    """Every card the chosen character has been offered: score, offered, picked and pick rate.

    One instant query fetches all three metrics as rows of (card, metric name,
    value); "grouping to matrix" turns that into one row per card with a column
    per metric.
    """
    score, offered, picked = ("sts_card_reward_score", "sts_card_reward_offered", "sts_card_reward_picked")
    query = f'{{__name__=~"{score}|{offered}|{picked}", context="$character"}}'
    return {"type": "table", "title": title, "description": description, "datasource": DATASOURCE,
            "targets": [{**t, "format": "table"} for t in targets([(query, "")], instant=True)],
            "transformations": [
                {"id": "groupingToMatrix", "options": {"columnField": "__name__", "rowField": "item",
                                                       "valueField": "Value"}},
                {"id": "calculateField", "options": {
                    "mode": "binary", "alias": "Pick rate", "replaceFields": False,
                    "binary": {"left": picked, "operator": "/", "right": offered}}},
                {"id": "organize", "options": {
                    "indexByName": {"item\\__name__": 0, score: 1, offered: 2, picked: 3, "Pick rate": 4},
                    "renameByName": {"item\\__name__": "Card", score: "Score (vs an average card)",
                                     offered: "Offered", picked: "Picked"}}},
            ],
            "fieldConfig": {"defaults": {"decimals": 1}, "overrides": [
                {"matcher": {"id": "byName", "options": "Score (vs an average card)"},
                 "properties": [{"id": "unit", "value": "percentunit"}, {"id": "min", "value": 0},
                                {"id": "max", "value": 1},
                                {"id": "custom.cellOptions", "value": {"type": "gauge", "mode": "gradient"}},
                                {"id": "color", "value": {"mode": "continuous-RdYlGr"}}]},
                {"matcher": {"id": "byName", "options": "Pick rate"},
                 "properties": [{"id": "unit", "value": "percentunit"}]}]},
            "options": {"showHeader": True, "cellHeight": "sm",
                        "sortBy": [{"displayName": "Score (vs an average card)", "desc": True}]}}


def enough_runs(expr, by="character", window=W):
    """expr, only where the window has at least MIN_RUNS runs (per character when by is set)."""
    group = f"sum by ({by}) " if by else "sum "
    return f"({expr}) and on({by or ''}) ({group}(increase({RUNS}[{window}])) >= {MIN_RUNS})"


def per_run(numerator, by="character", window=W, zero_if_none=False):
    """A sum per run: e.g. mean floor = floors added up / runs, over window.

    zero_if_none: for counters that only appear once something first happens
    (reaching act 3, a win): until then, 0 rather than no line at all.
    """
    group = f"sum by ({by}) " if by else "sum "
    top = f"{group}(rate({numerator}[{window}]))"
    if zero_if_none:
        top = f"({top} or {group}(rate({RUNS}[{window}])) * 0)"
    return enough_runs(f"{top} / {group}(rate({RUNS}[{window}]))", by, window)


CLIMBED_BUCKET = "sts_episode_floors_climbed_bucket"


def boss_share(act):
    """Share of runs that reached act's boss fight."""
    return per_run(f'sts_episodes_reached_boss_total{{act="{act}"}}', by=None, zero_if_none=True)


def boss_win_rate(act, by=None):
    """Of the runs that reached act's boss, the share that went on to the next act (or won, after act 3)."""
    group = f"sum by ({by}) " if by else "sum "
    if act == "3":
        beaten = f'{group}(rate(sts_episodes_total{{outcome="victory"}}[{W}]))'
    else:
        beaten = f'{group}(rate(sts_episodes_reached_act_total{{act="{int(act) + 1}"}}[{W}]))'
    reached = f'{group}(rate(sts_episodes_reached_boss_total{{act="{act}"}}[{W}]))'
    return enough_runs(f"({beaten} or {reached} * 0) / {reached}", by)


def ratio(numerator, denominator, by="character"):
    """One counter's rate over another's, by character: e.g. turns ended early / turns ended."""
    return enough_runs(f"sum by ({by}) (rate({numerator}[{W}])) / sum by ({by}) (rate({denominator}[{W}]))", by)


def climbed_quantile(q):
    return f"histogram_quantile({q}, sum by (le) (rate({CLIMBED_BUCKET}[{W}])))"


# A run's reward can be below 0, and counters can't go down: it's reported as two sums (sts2/metrics.py).
REWARD = "sts_episode_reward_gain_sum"
REWARD_LOSS = "sts_episode_reward_loss_sum"


def mean_reward(by="character", window=W):
    group = f"sum by ({by}) " if by else "sum "
    return enough_runs(f"({group}(rate({REWARD}[{window}])) - {group}(rate({REWARD_LOSS}[{window}]))) / "
                       f"{group}(rate({RUNS}[{window}]))", by, window)


def range_per_run(numerator, by="character", zero_if_none=False):
    """A sum per run over the selected time range (zero_if_none: as for per_run)."""
    top = f"sum by ({by}) (increase({numerator}[$__range]))"
    if zero_if_none:
        top = f"({top} or sum by ({by}) (increase({RUNS}[$__range])) * 0)"
    return f"{top} / sum by ({by}) (increase({RUNS}[$__range]))"


# How far runs get, as the counter of runs that got past each boss: beating
# the act 1 boss is reaching act 2, the act 2 boss act 3, the act 3 boss a win.
BEAT_BOSS = {"1": 'sts_episodes_reached_act_total{act="2"}',
             "2": 'sts_episodes_reached_act_total{act="3"}',
             "3": 'sts_episodes_total{outcome="victory"}'}
WINS = BEAT_BOSS["3"]


def build():
    layout = Layout()

    layout.section("Is it learning?")
    layout.add(timeseries("Mean floors climbed", "Floors climbed over the whole run (act 1 is floors 1-17, "
                          "act 2 adds its own on top), by character and for all. Dashed grey: the policy "
                          "version (right axis).",
                          [(per_run("sts_episode_floors_climbed_sum"), "{{character}}"),
                           (per_run("sts_episode_floors_climbed_sum", by=None), "all")], version_line=True), 12, 9)
    layout.add(timeseries("Runs reaching act 2", "Share of runs that got past the act 1 boss, by character.",
                          [(per_run('sts_episodes_reached_act_total{act="2"}', zero_if_none=True), "{{character}}"),
                           (per_run('sts_episodes_reached_act_total{act="2"}', by=None, zero_if_none=True), "all")],
                          unit="percentunit", version_line=True, min_zero=True), 12, 9)
    layout.add(against_version("Floors climbed by version", "Each point: the mean floors climbed at one moment, "
                               "against the version playing then.", per_run("sts_episode_floors_climbed_sum", by=None), "floors"), 12, 8)
    layout.add(against_version("Act 2 rate by version", "Each point: the share of runs reaching act 2 at one "
                               "moment, against the version playing then.",
                               per_run('sts_episodes_reached_act_total{act="2"}', by=None, zero_if_none=True), "act 2",
                               unit="percentunit"), 12, 8)
    layout.add(timeseries("Mean reward per run", "The training signal itself, by character.",
                          [(mean_reward(), "{{character}}"), (mean_reward(by=None), "all")],
                          version_line=True), 12, 8)
    layout.add(timeseries("Mean decisions per run", "Longer runs usually mean it survives longer.",
                          [(per_run("sts_episode_steps_sum"), "{{character}}")]), 12, 8)

    layout.section("How far each character gets")
    layout.add(stat("Runs won (in range)", "Runs won (act 3's boss beaten) during the selected time range, "
                    "all characters. Set the range to e.g. 30 days for the all-time count.",
                    [(f"round(sum(increase({WINS}[$__range]))) or vector(0)", "")]), 4, 8)
    layout.add(character_table(
        "By character (in range)", "Over the selected time range: runs played, and the share of all runs "
        "that beat each act's boss (act 3's boss = the run won).",
        [("Runs", f"round(sum by (character) (increase({RUNS}[$__range])))", "short"),
         ("Wins", f"round(sum by (character) (increase({WINS}[$__range])) "
                  f"or sum by (character) (increase({RUNS}[$__range])) * 0)", "short"),
         *((f"Beat act {act} boss", range_per_run(BEAT_BOSS[act], zero_if_none=True), "percentunit")
           for act in ("1", "2", "3"))]), 10, 8)
    layout.add(timeseries("Beat act 2 boss, by character", "Share of runs that beat the act 2 boss "
                          "(reached act 3). Act 1's is \"Runs reaching act 2\" above.",
                          [(per_run(BEAT_BOSS["2"], zero_if_none=True), "{{character}}"),
                           (per_run(BEAT_BOSS["2"], by=None, zero_if_none=True), "all")],
                          unit="percentunit", min_zero=True), 10, 8)
    layout.add(timeseries("Win rate, by character", "Share of runs won. Wins are rare: pick the 1h "
                          "smoothing to see a steadier line.",
                          [(per_run(WINS, zero_if_none=True), "{{character}}"),
                           (per_run(WINS, by=None, zero_if_none=True), "all")],
                          unit="percentunit", min_zero=True, version_line=True), 14, 8)
    layout.add(timeseries("Wins per hour, by character", "Runs won in the last hour, by character.",
                          [(f"sum by (character) (increase({WINS}[1h]))", "{{character}}"),
                           (f"sum(increase({WINS}[1h])) or vector(0)", "all")], min_zero=True), 10, 8)

    layout.section("Past the first boss")
    layout.add(timeseries("Bosses reached and beaten", "For each act: the share of all runs that reached its "
                          "boss fight, and the share of those that beat it. Once nearly every run reaches "
                          "the act 1 boss, its win rate is the number to watch.",
                          [(boss_share("1"), "reach act 1 boss"), (boss_win_rate("1"), "beat act 1 boss"),
                           (boss_share("2"), "reach act 2 boss"), (boss_win_rate("2"), "beat act 2 boss"),
                           (boss_share("3"), "reach act 3 boss"), (boss_win_rate("3"), "beat act 3 boss")],
                          unit="percentunit", min_zero=True), 12, 9)
    layout.add(timeseries("Act 1 boss win rate, by character", "Of the runs that reached the act 1 boss, the "
                          "share that beat it.", [(boss_win_rate("1", by="character"), "{{character}}")],
                          unit="percentunit", min_zero=True, version_line=True), 12, 9)
    layout.add(timeseries("Floors climbed: median and best runs", "The median run, and how far the best 10% "
                          "and 1% of runs got. The top percentiles move first when it starts getting further.",
                          [(climbed_quantile(0.5), "median"), (climbed_quantile(0.9), "best 10%"),
                           (climbed_quantile(0.99), "best 1%")], min_zero=True), 12, 9)
    layout.add(heatmap("Where runs end", "Runs ending at each number of floors climbed, over time. Bands are "
                       "where runs stop: one at ~17 is the act 1 boss; a band moving up is progress.",
                       f"sum by (le) (increase({CLIMBED_BUCKET}[$__rate_interval]))"), 12, 9)

    layout.section("How it plays")
    layout.add(timeseries("Turns ended early", "Share of turns it ended with energy left and a card it could "
                          "have played. Some are right (saving a card for later), most are waste.",
                          [(ratio("sts_turns_ended_early_total", "sts_turns_ended_total"), "{{character}}")],
                          unit="percentunit", min_zero=True), 8, 8)
    layout.add(timeseries("Potions: used per run, and held when it died", "Potions it used per run, and how many "
                          "it still had when it died: dying with potions is waste.",
                          [(per_run("sts_potions_used_total", by=None), "used per run"),
                           (f"sum(rate(sts_potions_held_at_death_sum[{W}])) / "
                            f"sum(rate(sts_episodes_total{{outcome=\"defeat\"}}[{W}]))", "held at death")],
                          min_zero=True), 8, 8)
    layout.add(timeseries("Campfires: share spent upgrading", "Of its campfire choices, the share that were "
                          "SMITH (upgrade a card) rather than HEAL, by character.",
                          [(ratio('sts_rest_choices_total{option="SMITH"}', "sts_rest_choices_total"),
                            "{{character}}")], unit="percentunit", min_zero=True), 8, 8)

    layout.section("What it does (over the selected time range)")
    layout.add(bars("Mean floors climbed by character", "Which character it plays best and worst.",
                    [(range_per_run("sts_episode_floors_climbed_sum"), "{{character}}")]), 8, 8)
    layout.add(bars("Deadliest encounters", "Defeats by the fight they happened in (top 15).",
                    [("topk(15, sum by (encounter, room_type) (increase(sts_deaths_total[$__range])))",
                      "{{encounter}} ({{room_type}})")], decimals=0), 10, 8)
    layout.add(bars("How runs ended", "victory, defeat, cut_off (too long: a loop) or host_error (the game "
                    "process failed).", [("sum by (outcome) (increase(sts_episodes_total[$__range]))",
                                          "{{outcome}}")], decimals=0), 6, 8)
    layout.add(timeseries("Runs per minute", "Runs finished per minute, by character.",
                          [(f"sum by (character) (rate(sts_episodes_total[{W}])) * 60", "{{character}}")],
                          min_zero=True), 24, 7)

    layout.section("What it likes: card rewards ($character)")
    layout.add(bars("Top 10 cards", "The cards it picks most over others when offered, as the chance it "
                    "picks each over an average card (50% = average). Ranked from every card reward, so a "
                    "preference carries across offers; rarely offered cards stay near 50% until there is "
                    "evidence, and recent versions' picks count most.",
                    [('topk(10, sts_card_reward_score{context="$character"})', "{{item}}")],
                    unit="percentunit"), 8, 12)
    layout.add(card_table("Every card offered", "All of this character's cards it has been offered, best "
                          "first (click a header to sort). Skip is ranked too: cards below it are ones it "
                          "would rather skip. Offered and picked count recent versions most; pick rate = "
                          "picked / offered."), 16, 12)

    layout.section("Learner")
    layout.add(timeseries("Losses", "PPO policy loss (left) and value loss (right) of the latest round.",
                          [("learner_policy_loss", "policy loss"), ("learner_value_loss", "value loss")],
                          right=("value loss",)), 8, 8)
    layout.add(timeseries("Entropy", "How spread out the policy's choices are. Falls as it grows more "
                          "certain; a collapse to ~0 early means it stopped exploring.",
                          [("-learner_entropy_loss", "entropy")]), 8, 8)
    layout.add(timeseries("Approx KL", "How far each update moved the policy. Healthy PPO: roughly 0.005-0.03.",
                          [("learner_approx_kl", "approx KL")], min_zero=True), 8, 8)
    layout.add(timeseries("Explained variance", "How well the value head predicts returns: 1 perfect, 0 no "
                          "better than the mean, below 0 worse. Should rise above 0.",
                          [("learner_explained_variance", "explained variance")]), 8, 8)
    layout.add(timeseries("Steps per second", "Experience trained on per second, publish to publish.",
                          [("learner_steps_per_second", "steps/s")], min_zero=True), 8, 8)
    layout.add(timeseries("Round time", "Seconds per round, and how much of it was the learner training "
                          "(the rest is actors playing).",
                          [("learner_round_seconds", "round"), ("learner_train_seconds", "training")],
                          unit="s", min_zero=True), 8, 8)

    layout.section("Pipeline")
    layout.add(stat("Policy version", "Version of the weights the learner last published. Drops to 0 briefly "
                    "if the coordinator restarts, until the learner republishes.",
                    [("coordinator_weights_version", "")]), 4, 4)
    layout.add(stat("Since the learner's last ack", "Time since the learner last finished a round (trained, "
                    "checkpointed, acked). A round takes under a minute: minutes here means training is stuck.",
                    [("time() - coordinator_last_ack_timestamp_seconds", "")], unit="s",
                    thresholds=[{"color": "green", "value": None}, {"color": "orange", "value": 120},
                                {"color": "red", "value": 300}]), 5, 4)
    layout.add(stat("Current round", "Rollouts held for the round in progress, out of the round size (one per "
                    "actor).", [("coordinator_round_rollouts", "held"), ("coordinator_round_size", "of")],
                    text_mode="value_and_name"), 5, 4)
    layout.add(stat("Rounds trained (in range)", "Rounds the learner acked during the selected time range.",
                    [("sum(increase(coordinator_rounds_acked_total[$__range]))", "")]), 5, 4)
    layout.add(stat("Steps trained (in range)", "Experience the learner trained on during the selected range.",
                    [("sum(increase(learner_steps_trained_total[$__range]))", "")], unit="short"), 5, 4)
    layout.add(timeseries("Policy version over time", "One step up per round the learner trains on.",
                          [("coordinator_weights_version", "version")]), 12, 8)
    layout.add(timeseries("Rounds per minute", "How fast training goes: rounds the learner acked per minute.",
                          [(f"sum(rate(coordinator_rounds_acked_total[{W}])) * 60", "rounds/min")],
                          min_zero=True), 12, 8)
    layout.add(timeseries("Rollouts per minute, by result", "What happened to each rollout actors submitted. "
                          "Nearly all should be accepted; refused_stale spikes when the learner or coordinator "
                          "restarts.", [(f"sum by (result) (rate(coordinator_rollouts_total[{W}])) * 60",
                                         "{{result}}")], min_zero=True), 12, 8)
    layout.add(timeseries("Stats reported", "Numbers actors and the learner reported per minute. Any rejected "
                          "ones are a bug in the reporting code: the coordinator logs why.",
                          [(f"sum by (result) (rate(coordinator_stats_total[{W}])) * 60", "{{result}}")],
                          min_zero=True), 12, 8)

    smoothing = {"type": "custom", "name": "smoothing", "label": "Smoothing", "query": "5m,15m,30m,1h",
                 "current": {"text": "15m", "value": "15m"},
                 "options": [{"text": v, "value": v, "selected": v == "15m"} for v in ("5m", "15m", "30m", "1h")]}
    character = {"type": "query", "name": "character", "label": "Character", "datasource": DATASOURCE,
                 "query": {"query": "label_values(sts_card_reward_score, context)", "refId": "character"},
                 "definition": "label_values(sts_card_reward_score, context)", "refresh": 2, "sort": 1}
    return {"uid": "sts-training", "title": "Slay the Spire 2 training", "tags": ["slay-the-spire"],
            "timezone": "browser", "refresh": "30s", "schemaVersion": 41, "version": 1, "editable": True,
            "time": {"from": "now-6h", "to": "now"}, "panels": layout.panels,
            "templating": {"list": [smoothing, character]}, "annotations": {"list": []}}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=2) + "\n")
    print(f"wrote {OUT}")
