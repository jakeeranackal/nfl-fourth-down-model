"""
NFL Fourth Down Decision Model
================================
Computes optimal go/punt/kick decisions on 4th down using expected points
added (EPA) from nflfastR play-by-play data (2021-2024).

Usage:
    python fourth_down_model.py                  # fetches live data
    python fourth_down_model.py --use-sample     # runs on data/sample_pbp.csv
"""

import argparse
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEASONS = [2021, 2022, 2023, 2024]
SNAP_DISTANCE = 17  # yards added to yardline_100 for FG distance
MIN_FG_DISTANCE = 18  # shortest realistic FG attempt (0-yard line + snap)
MAX_FG_DISTANCE = 65  # beyond this, no attempt

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Decision:
    """Result of the recommend() function."""

    recommended: str  # "GO FOR IT", "PUNT", or "FIELD GOAL"
    ev_go: Optional[float]
    ev_punt: float
    ev_fg: Optional[float]
    convert_prob: Optional[float]
    fg_make_prob: Optional[float]

    def __str__(self) -> str:
        lines = [
            f"Recommended: {self.recommended}",
            f"  Go for it EV : {self.ev_go:+.3f}" if self.ev_go is not None else "  Go for it EV : N/A",
            f"  Punt EV      : {self.ev_punt:+.3f}",
            f"  Field goal EV: {self.ev_fg:+.3f}" if self.ev_fg is not None else "  Field goal EV: out of range",
        ]
        if self.convert_prob is not None:
            lines.append(f"  Conversion probability: {self.convert_prob:.1%}")
        if self.fg_make_prob is not None:
            lines.append(f"  FG make probability   : {self.fg_make_prob:.1%}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FourthDownModel:
    """
    Fit a fourth-down decision model from nflfastR play-by-play data.

    Parameters
    ----------
    None — call fit() to load and train on actual data.
    """

    def __init__(self) -> None:
        self._fitted = False
        self._convert_table: Optional[pd.DataFrame] = None
        self._punt_model: Optional[dict] = None
        self._fg_model: Optional[dict] = None
        self._ep_lookup: Optional[pd.DataFrame] = None
        self._team_decisions: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, years: list[int] = SEASONS, use_sample: bool = False) -> "FourthDownModel":
        """
        Load play-by-play data and fit all sub-models.

        Parameters
        ----------
        years       : NFL seasons to include (list of ints)
        use_sample  : if True, load from data/sample_pbp.csv instead of nfl_data_py
        """
        pbp = self._load_data(years, use_sample)

        print("Fitting conversion probability model...")
        self._convert_table = self._fit_conversion_model(pbp)

        print("Fitting punt distance model...")
        self._punt_model = self._fit_punt_model(pbp)

        print("Fitting field goal probability model...")
        self._fg_model = self._fit_fg_model(pbp)

        print("Building EP lookup table...")
        self._ep_lookup = self._build_ep_lookup(pbp)

        print("Computing team decision alignment...")
        self._team_decisions = self._compute_team_alignment(pbp)

        self._fitted = True
        print("Model ready.")
        return self

    def _load_data(self, years: list[int], use_sample: bool) -> pd.DataFrame:
        if use_sample:
            print("Loading sample data from data/sample_pbp.csv...")
            pbp = pd.read_csv("data/sample_pbp.csv", low_memory=False)
        else:
            try:
                import nfl_data_py as nfl
                print(f"Fetching nflfastR play-by-play data for {years}...")
                pbp = nfl.import_pbp_data(years, downcast=True, cache=True)
            except ImportError:
                raise ImportError(
                    "nfl_data_py not installed. Run: pip install nfl_data_py\n"
                    "Or use --use-sample to run on sample data."
                )

        # Normalize column names to lowercase
        pbp.columns = [c.lower() for c in pbp.columns]

        required = {"down", "ydstogo", "yardline_100", "ep", "play_type"}
        missing = required - set(pbp.columns)
        if missing:
            raise ValueError(f"PBP data missing expected columns: {missing}")

        return pbp

    # ------------------------------------------------------------------
    # Sub-model: Conversion probability
    # ------------------------------------------------------------------

    def _fit_conversion_model(self, pbp: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate P(convert | ydstogo, yardline_100_bin) from 4th down plays
        where the offense attempted to convert (play_type in run/pass).
        """
        fourth = pbp[
            (pbp["down"] == 4)
            & (pbp["play_type"].isin(["run", "pass"]))
            & (pbp["ydstogo"] <= 20)
            & (pbp["yardline_100"] >= 1)
            & (pbp["yardline_100"] <= 99)
        ].copy()

        fourth["ydstogo_bin"] = pd.cut(
            fourth["ydstogo"],
            bins=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20],
            labels=["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "10+"],
        )
        fourth["yardline_bin"] = pd.cut(
            fourth["yardline_100"],
            bins=[0, 20, 40, 60, 80, 100],
            labels=["inside_20", "20-40", "40-60", "60-80", "80+"],
        )

        if "fourth_down_converted" in fourth.columns:
            convert_col = "fourth_down_converted"
        else:
            # Fallback: yards_gained >= ydstogo
            fourth["fourth_down_converted"] = (
                fourth.get("yards_gained", pd.Series(dtype=float)) >= fourth["ydstogo"]
            ).astype(int)
            convert_col = "fourth_down_converted"

        table = (
            fourth.groupby(["ydstogo_bin", "yardline_bin"], observed=True)[convert_col]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "convert_prob", "count": "n_plays"})
        )

        return table

    # ------------------------------------------------------------------
    # Sub-model: Punt distance
    # ------------------------------------------------------------------

    def _fit_punt_model(self, pbp: pd.DataFrame) -> dict:
        """
        Linear model: net_yards = a + b * yardline_100
        Returns dict with coefficients {a, b}.
        """
        punts = pbp[pbp["play_type"] == "punt"].copy()

        if "kick_distance" in punts.columns and "return_yards" in punts.columns:
            punts["net_yards"] = punts["kick_distance"].fillna(40) - punts["return_yards"].fillna(0)
        elif "punt_net_yards" in punts.columns:
            punts["net_yards"] = punts["punt_net_yards"]
        else:
            # Approximate: average NFL net punt is ~41 yards
            return {"a": 41.0, "b": 0.0}

        punts = punts.dropna(subset=["net_yards", "yardline_100"])
        punts = punts[(punts["net_yards"] > 0) & (punts["net_yards"] < 80)]

        if len(punts) < 100:
            return {"a": 41.0, "b": 0.0}

        coeffs = np.polyfit(punts["yardline_100"], punts["net_yards"], 1)
        return {"a": float(coeffs[1]), "b": float(coeffs[0])}

    # ------------------------------------------------------------------
    # Sub-model: FG make probability
    # ------------------------------------------------------------------

    def _fit_fg_model(self, pbp: pd.DataFrame) -> dict:
        """
        Logistic curve: P(make) = 1 / (1 + exp(b0 + b1 * distance))
        Fit from historical field_goal_result.
        """
        fgs = pbp[pbp["play_type"] == "field_goal"].copy()

        if "field_goal_result" not in fgs.columns or "kick_distance" not in fgs.columns:
            # Fallback coefficients (league average curve)
            return {"b0": -7.0, "b1": 0.15}

        fgs = fgs.dropna(subset=["field_goal_result", "kick_distance"])
        fgs["made"] = (fgs["field_goal_result"] == "made").astype(int)
        fgs = fgs[(fgs["kick_distance"] >= 17) & (fgs["kick_distance"] <= 65)]

        if len(fgs) < 100:
            return {"b0": -7.0, "b1": 0.15}

        from sklearn.linear_model import LogisticRegression

        X = fgs[["kick_distance"]].values
        y = fgs["made"].values
        clf = LogisticRegression().fit(X, y)
        return {"b0": float(clf.intercept_[0]), "b1": float(clf.coef_[0][0])}

    # ------------------------------------------------------------------
    # EP lookup table
    # ------------------------------------------------------------------

    def _build_ep_lookup(self, pbp: pd.DataFrame) -> pd.DataFrame:
        """
        Average EP by yardline_100 (1–99), used to estimate EP at any position.
        """
        ep_data = pbp.dropna(subset=["ep", "yardline_100"]).copy()
        ep_data = ep_data[
            (ep_data["yardline_100"] >= 1)
            & (ep_data["yardline_100"] <= 99)
        ]
        lookup = (
            ep_data.groupby("yardline_100")["ep"]
            .mean()
            .reset_index()
            .rename(columns={"ep": "avg_ep"})
        )
        return lookup

    def _ep_at(self, yardline_100: float) -> float:
        """Look up average EP at a given yardline (1=goal line, 99=own 1)."""
        if self._ep_lookup is None:
            # Approximate EP from a simple linear proxy
            return (50 - yardline_100) * 0.07

        yl = int(round(np.clip(yardline_100, 1, 99)))
        row = self._ep_lookup[self._ep_lookup["yardline_100"] == yl]
        if len(row) == 0:
            return (50 - yl) * 0.07
        return float(row["avg_ep"].iloc[0])

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def _get_convert_prob(self, ydstogo: int, yardline_100: int) -> float:
        if self._convert_table is None:
            # Rough population averages by ydstogo
            avg_rates = {1: 0.74, 2: 0.60, 3: 0.51, 4: 0.45, 5: 0.40,
                         6: 0.36, 7: 0.32, 8: 0.29, 9: 0.27, 10: 0.25}
            return avg_rates.get(min(ydstogo, 10), 0.22)

        yl_label = (
            "inside_20" if yardline_100 <= 20
            else "20-40" if yardline_100 <= 40
            else "40-60" if yardline_100 <= 60
            else "60-80" if yardline_100 <= 80
            else "80+"
        )
        ytg_label = str(min(ydstogo, 10)) if ydstogo <= 10 else "10+"

        row = self._convert_table[
            (self._convert_table["ydstogo_bin"].astype(str) == ytg_label)
            & (self._convert_table["yardline_bin"].astype(str) == yl_label)
        ]
        if len(row) == 0 or row["n_plays"].iloc[0] < 10:
            return self._get_convert_prob.__wrapped__(ydstogo)  # type: ignore
        return float(row["convert_prob"].iloc[0])

    def _get_punt_landing(self, yardline_100: int) -> int:
        """Estimated opponent's yardline after punt (1–99, from their perspective)."""
        if self._punt_model is None:
            net = 41.0
        else:
            net = self._punt_model["a"] + self._punt_model["b"] * yardline_100

        # Opponent's yardline_100 (distance from their goal line)
        opponent_yl = max(1, min(99, 100 - yardline_100 - int(net)))
        # Pin inside 20 if punt would go to endzone
        if 100 - yardline_100 - int(net) <= 0:
            opponent_yl = 80  # touchback -> they get it at their 20 (yl=80)
        return opponent_yl

    def _get_fg_prob(self, yardline_100: int) -> Optional[float]:
        """P(make FG) given yardline_100. Returns None if out of range."""
        distance = yardline_100 + SNAP_DISTANCE
        if distance > MAX_FG_DISTANCE or distance < MIN_FG_DISTANCE:
            return None
        if self._fg_model is None:
            b0, b1 = -7.0, 0.15
        else:
            b0 = self._fg_model["b0"]
            b1 = self._fg_model["b1"]
        prob = 1 / (1 + np.exp(-(b0 + b1 * distance)))
        return float(np.clip(prob, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Recommendation
    # ------------------------------------------------------------------

    def recommend(
        self,
        yardline: int,
        ydstogo: int,
        score_diff: int = 0,
        quarter: int = 3,
    ) -> Decision:
        """
        Return optimal 4th down decision for a given game situation.

        Parameters
        ----------
        yardline   : yards from opponent's goal line (1 = at the 1, 50 = midfield)
        ydstogo    : yards needed for a first down
        score_diff : score for offense minus score for defense (negative = trailing)
        quarter    : 1–4 (or 5 for OT)

        Returns
        -------
        Decision dataclass with recommended action and EVs for each option.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        yardline = int(np.clip(yardline, 1, 99))
        ydstogo = int(np.clip(ydstogo, 1, 20))

        # --- Go for it ---
        p_convert = self._get_convert_prob(ydstogo, yardline)
        ep_success = self._ep_at(max(1, yardline - ydstogo))        # 1st down gained
        ep_fail = -self._ep_at(max(1, 100 - yardline))              # opponent takes over at spot
        ev_go = p_convert * ep_success + (1 - p_convert) * ep_fail

        # --- Punt ---
        opp_yl_after_punt = self._get_punt_landing(yardline)
        ep_opp_after_punt = self._ep_at(opp_yl_after_punt)
        ev_punt = -ep_opp_after_punt  # opponent's expected points is our negative

        # --- Field Goal ---
        p_make = self._get_fg_prob(yardline)
        if p_make is not None:
            ep_opp_after_miss = -self._ep_at(max(1, 100 - yardline))
            ev_fg = p_make * 3.0 + (1 - p_make) * ep_opp_after_miss
        else:
            ev_fg = None

        # --- Choose best ---
        options = {"GO FOR IT": ev_go, "PUNT": ev_punt}
        if ev_fg is not None:
            options["FIELD GOAL"] = ev_fg

        recommended = max(options, key=lambda k: options[k])

        return Decision(
            recommended=recommended,
            ev_go=ev_go,
            ev_punt=ev_punt,
            ev_fg=ev_fg,
            convert_prob=p_convert,
            fg_make_prob=p_make,
        )

    # ------------------------------------------------------------------
    # Team alignment report
    # ------------------------------------------------------------------

    def _compute_team_alignment(self, pbp: pd.DataFrame) -> pd.DataFrame:
        """
        For each team, compare actual 4th down decisions to model recommendations.
        Returns a DataFrame with team, n_decisions, alignment_score.
        """
        fourth = pbp[
            (pbp["down"] == 4)
            & (pbp["play_type"].isin(["run", "pass", "punt", "field_goal"]))
            & (pbp["yardline_100"].between(1, 99))
            & (pbp["ydstogo"].between(1, 20))
        ].copy()

        if "posteam" not in fourth.columns or len(fourth) == 0:
            return pd.DataFrame()

        records = []
        for _, row in fourth.iterrows():
            try:
                rec = self.recommend(
                    yardline=int(row["yardline_100"]),
                    ydstogo=int(row["ydstogo"]),
                    score_diff=int(row.get("score_differential", 0) or 0),
                    quarter=int(row.get("qtr", 3) or 3),
                )
                actual = row["play_type"]
                actual_decision = (
                    "GO FOR IT" if actual in ("run", "pass")
                    else "PUNT" if actual == "punt"
                    else "FIELD GOAL"
                )
                records.append({
                    "team": row["posteam"],
                    "match": int(actual_decision == rec.recommended),
                })
            except Exception:
                continue

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        alignment = (
            df.groupby("team")["match"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "alignment_score", "count": "n_decisions"})
            .sort_values("alignment_score", ascending=False)
        )
        return alignment

    def team_alignment_report(self, year: Optional[int] = None) -> pd.DataFrame:
        """
        Print and return the team analytics alignment table.
        Filters to a specific year if provided (requires season column in pbp).
        """
        if not self._fitted or self._team_decisions is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        df = self._team_decisions.copy()
        df["rank"] = range(1, len(df) + 1)
        df["alignment_score"] = df["alignment_score"].round(3)
        df = df[["rank", "team", "alignment_score", "n_decisions"]]

        print("\n=== Team 4th Down Analytics Alignment (most to least) ===")
        print(df.to_string(index=False))
        return df


# ---------------------------------------------------------------------------
# Decision table (batch)
# ---------------------------------------------------------------------------


def build_decision_table(model: FourthDownModel) -> pd.DataFrame:
    """
    Build a full 4th down decision table across all relevant yard-line/ydstogo combos.
    """
    rows = []
    for ydstogo in [1, 2, 3, 4, 5, 7, 10]:
        for yardline in range(5, 100, 5):
            rec = model.recommend(yardline=yardline, ydstogo=ydstogo, score_diff=0, quarter=3)
            rows.append({
                "yardline": yardline,
                "ydstogo": ydstogo,
                "recommended": rec.recommended,
                "ev_go": round(rec.ev_go, 3) if rec.ev_go is not None else None,
                "ev_punt": round(rec.ev_punt, 3),
                "ev_fg": round(rec.ev_fg, 3) if rec.ev_fg is not None else None,
                "convert_prob": round(rec.convert_prob, 3) if rec.convert_prob is not None else None,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="NFL Fourth Down Decision Model")
    parser.add_argument("--use-sample", action="store_true", help="Use data/sample_pbp.csv")
    parser.add_argument("--yardline", type=int, default=None)
    parser.add_argument("--ydstogo", type=int, default=None)
    parser.add_argument("--score-diff", type=int, default=0)
    parser.add_argument("--quarter", type=int, default=3)
    parser.add_argument("--team-report", action="store_true")
    parser.add_argument("--decision-table", action="store_true")
    args = parser.parse_args()

    model = FourthDownModel()
    model.fit(use_sample=args.use_sample)

    if args.yardline is not None and args.ydstogo is not None:
        rec = model.recommend(args.yardline, args.ydstogo, args.score_diff, args.quarter)
        print(f"\n4th & {args.ydstogo} from opponent's {args.yardline}")
        print(rec)

    if args.team_report:
        model.team_alignment_report()

    if args.decision_table:
        table = build_decision_table(model)
        print("\n=== Full Decision Table (neutral game state, Q3) ===")
        print(table.to_string(index=False))
        table.to_csv("data/decision_table.csv", index=False)
        print("\nSaved to data/decision_table.csv")


if __name__ == "__main__":
    main()
