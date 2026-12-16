# Test simple pick rules on every historical prop (morning line, best price, he played).
# Rule 7 is the one in use (make_board.py).
# Reads data/picks/picks_backtest.parquet (made by model_picks.py). Run:
#   .venv\Scripts\python.exe test_pick_rules.py
import numpy as np
import polars as pl

d = pl.read_parquet("data/picks/picks_backtest.parquet").filter(pl.col("played") & pl.col("y").is_not_null())
line = d["line"].to_numpy()
mean = d["rec_mean"].to_numpy()
pm = d["p_model"].to_numpy()                    # model P(over) at the line
pk = d["p_over_power"].to_numpy()               # market P(over), margin removed
pb = d["p_blend"].to_numpy()                    # blended P(over)
dO, dU = d["best_over_decimal"].to_numpy(), d["best_under_decimal"].to_numpy()
y = d["y"].to_numpy().astype(float)
season = d["season"].to_numpy()

# picks: +1 = over, -1 = under, 0 = no pick
r1 = np.where(mean - line >= 1, 1, np.where(line - mean >= 1, -1, 0))
r2 = np.where(pm - pk >= 0.10, 1, np.where(pk - pm >= 0.10, -1, 0))
r3 = np.where(r1 != 0, r1, r2)                  # either rule; counted once
r3 = np.where((r1 != 0) & (r2 != 0) & (r1 != r2), 0, r3)   # the two rules disagree -> no pick
dec = lambda side: np.where(side == 1, dO, dU)
pwin = lambda side: np.where(side == 1, pb, 1 - pb)
ev3 = pwin(r3) * (dec(r3) - 1) - (1 - pwin(r3))           # blended EV of the rule-3 pick
r4 = np.where(ev3 <= 0.20, r3, 0)                          # drop picks with blended EV above 20%
stake5 = np.where((r4 != 0) & (ev3 >= 0.05) & (ev3 < 0.10), 1.0,
                  np.where((r4 != 0) & (ev3 >= 0.10) & (ev3 <= 0.20), 2.0, 0.0))

# rule 6: rule 5's bets at their stakes, plus every other rule-2 pick at 1 unit
r6 = np.where(stake5 > 0, r4, r2)
stake6 = np.where(stake5 > 0, stake5, np.where(r2 != 0, 1.0, 0.0))

# rule 7: rule 6, plus a prop with no rule-6 bet whose better side has a blended EV of 10-20% -> 2 units
evo, evu = pb * (dO - 1) - (1 - pb), (1 - pb) * (dU - 1) - pb
best_side, best_ev = np.where(evo >= evu, 1, -1), np.maximum(evo, evu)
ev_only = (stake6 == 0) & (best_ev >= 0.10) & (best_ev <= 0.20)
r7 = np.where(ev_only, best_side, r6)
stake7 = np.where(ev_only, 2.0, stake6)

rules = [("1. Mean at least 1 reception from the line", r1, None),
         ("2. Model % at least 10 points from market %", r2, None),
         ("3. Rule 1 or rule 2 (one pick per prop)", r3, None),
         ("4. Rule 3, blended EV not above 20%", r4, None),
         ("5. Rule 4 staked: EV 5-10% = 1u, 10-20% = 2u", r4, stake5),
         ("6. Rule 5, plus any other rule-2 pick at 1u", r6, stake6),
         ("7. Rule 6, plus blended EV 10-20% on any other prop at 2u (CURRENT)", r7, stake7)]

for name, side, stake in rules:
    st = np.where(side != 0, 1.0, 0.0) if stake is None else stake
    win = np.where(side == 1, y > line, y < line)
    push = y == line
    prof = np.where(st == 0, 0.0, np.where(push, 0.0, np.where(win, st * (dec(side) - 1), -st)))
    print(f"\n{name}")
    print(f"  {'Season':<7}{'Bets':>6}{'Record (W-L-P)':>18}{'Units bet':>11}{'Profit':>9}{'ROI':>8}")
    for s in sorted(set(season)) + ["Total"]:
        m = (st > 0) & ((season == s) if s != "Total" else True)
        w, l, p = int((m & win & ~push).sum()), int((m & ~win & ~push).sum()), int((m & push).sum())
        u, pr = st[m].sum(), prof[m].sum()
        print(f"  {str(s):<7}{m.sum():>6}{f'{w}-{l}-{p}':>18}{u:>11.0f}{pr:>+9.1f}{(pr / u if u else 0):>+8.1%}")
