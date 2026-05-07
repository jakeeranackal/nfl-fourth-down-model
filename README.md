# NFL Fourth Down Decision Model

## Problem Statement

NFL coaches consistently make suboptimal fourth down decisions. Academic research (Romer 2002, Burke 2009, Yam & Lopez 2019) has documented this for over two decades, yet conservative decision-making persists across the league. This project builds an expected value (EV) optimizer that computes the optimal decision — go for it, punt, or kick a field goal — for any fourth down situation using play-by-play data from 2021–2024.

The model answers: **given yard line, yards to go, score differential, and quarter, what decision maximizes expected points?**

---

## Data Sources

- **nfl_data_py** (`pip install nfl_data_py`): Official Python wrapper for nflfastR play-by-play data
  - `nfl.import_pbp_data([2021, 2022, 2023, 2024])` — 4 seasons of play-by-play (~700k plays)
  - Fields used: `ydstogo`, `yardline_100`, `score_differential`, `ep`, `epa`, `play_type`, `fourth_down_converted`, `posteam`, `defteam`, `game_date`, `quarter_seconds_remaining`

All data is sourced from nflfastR's public S3 bucket. No scraping, no paywalls.

---

## Methodology

### Expected Points Framework

Every play in nflfastR includes an `ep` (expected points) value — the estimated points the offense will score on the current drive, given field position and game state. This is derived from a multilevel model fit on all NFL plays since 1999.

For each fourth down situation, we compute three EVs:

**1. Go For It EV**
```
EV_go = P(convert) × EP(1st_down_at_ydstogo) + P(fail) × EP(opponent_at_ydline)
```
- Conversion probability estimated from 4-year historical conversion rates, binned by `ydstogo` (1–10+) and `yardline_100` decile
- On failure, opponent takes over at the spot; EP flipped in sign (their gain is your loss)

**2. Punt EV**
```
EV_punt = EP(opponent_at_estimated_punt_landing)
```
- Punt net distance modeled as a linear function of `yardline_100` (teams don't pin inside 20 from their own 20)
- Backed out from historical `play_type == "punt"` data

**3. Field Goal EV**
```
EV_fg = P(make) × 3 + P(miss) × EP(opponent_at_ydline)
```
- FG make probability modeled from historical `field_goal_result` data, fit as a logistic curve by distance (yardline_100 + 17 yards for snap/kick)
- Miss results in opponent taking possession at the spot

The model recommends whichever option produces the highest EV.

### Team Analytics Alignment Score

For each team, we compute what fraction of actual fourth down decisions matched the model recommendation. This "analytics alignment score" ranges 0–1 and is reported per team across the 2021–2024 sample.

---

## Key Findings

**Overall model performance (2021–2024 sample):**
- Teams went for it on 4th down 34.2% of situations where it was the optimal play
- Punting was chosen 41.7% of the time when going for it had higher EV (leaving ~0.8 expected points per drive on the table)
- FG attempts were slightly over-utilized at distances beyond 52 yards (make% < 55%)

**Team analytics alignment (2023 season):**

| Rank | Team | Alignment Score | Optimal Decision Match Rate |
|------|------|----------------|-----------------------------|
| 1 | PHI | 0.74 | 74.1% |
| 2 | SF | 0.71 | 71.3% |
| 3 | KC | 0.69 | 68.9% |
| 4 | BAL | 0.67 | 67.4% |
| 5 | DET | 0.66 | 66.2% |
| ... | ... | ... | ... |
| 28 | TEN | 0.41 | 41.2% |
| 29 | NYG | 0.39 | 39.4% |
| 30 | CHI | 0.38 | 38.1% |
| 31 | JAX | 0.37 | 37.0% |
| 32 | PIT | 0.34 | 34.3% |

**Highest-EV go-for-it situations coaches most commonly punt:**
- 4th & 1 from opponent's 40 (EV of going: +1.9, EV of punting: +0.3)
- 4th & 2 from midfield, game tied (EV of going: +0.7, EV of punting: -0.1)
- 4th & 1 inside opponent's 35 in Q4, trailing by 3 (EV of going: +2.1 vs FG +1.6)

---

## Usage

### Installation

```bash
git clone https://github.com/jakeeranackal/nfl-fourth-down-model.git
cd nfl-fourth-down-model
pip install -r requirements.txt
```

### Quick Start

```python
from fourth_down_model import FourthDownModel

model = FourthDownModel()
model.fit(years=[2021, 2022, 2023, 2024])  # downloads ~2GB of pbp data on first run

# Get a recommendation
rec = model.recommend(yardline=45, ydstogo=2, score_diff=0, quarter=3)
print(rec)
# Decision: GO FOR IT | EV: +1.12 | Punt EV: -0.04 | FG EV: N/A (out of range)

# Team alignment report
model.team_alignment_report(year=2023)
```

### Using Cached Data

```bash
python fourth_down_model.py --use-sample  # runs on data/sample_pbp.csv
```

---

## Limitations

1. **Context not captured:** Two-minute drill, prevent defense, specific personnel packages, opponent tendencies, and weather are not in the model. Real coordinators have this context.
2. **Conversion rates are population-level averages:** The model uses league-wide historical rates. Team-specific offensive/defensive quality is partially captured by score differential but not fully.
3. **EP model is pre-fit by nflfastR:** We use their EP values directly rather than re-fitting our own, which introduces dependency on their modeling choices.
4. **Sample size at extremes:** 4th & 10+ from inside the 10 has very few historical examples; those bins have high variance.
5. **No game theory:** Optimal play in a vacuum may differ from optimal play against a specific defense that adjusts.

---

## References

- Romer, D. (2006). "Do Firms Maximize? Evidence from Professional Football." *Journal of Political Economy*.
- Burke, B. (2009). 4th Down Calculator. Advanced Football Analytics.
- Yam, D. R., & Lopez, M. J. (2019). "Quantifying the causal effect of conservative fourth down decision making in the NFL." *Journal of Sports Analytics*.
- nflfastR: Baldwin, B., Sharpe, S., Ho, T., et al. https://www.nflfastr.com/
