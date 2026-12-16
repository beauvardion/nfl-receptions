# =============================================================================
#  NFL RECEPTIONS MODEL - PHASE 5: TARGET SHARE (who gets the team's targets)
#
#  WHAT IT DOES
#    Phase 4 simulated each team's targets in every simulated game. This script splits
#    those targets among the team's receivers, game by game, and so produces each
#    player's full distribution of targets.
#
#    1. Availability: P(each rostered WR/TE/RB plays) from the injury report, practice
#       status and recent snaps (gradient boosting, calibrated). Out = 0.
#    2. Target share among the players who play:
#         - a softmax over the team's active players (shares add to 1) whose score uses the
#           Bayesian player features (share, targets per route, route participation, ...),
#           with a DIRICHLET-MULTINOMIAL likelihood: shares wobble from game to game
#         - a gradient-boosted correction on top, using team composition (who is missing,
#           rank on the team and at the position, gap to the top target, ...)
#         - game script: when a team trails big late, its top targets lose share
#         - dispersion that depends on the player: stars' shares are steadier than
#           fringe players'
#       Refitted EVERY WEEK on a rolling three-season window (same rule as Phase 4).
#    3. Simulation on the stored Phase 3/4 games: for each simulated game, draw who plays,
#       each player's share (correlated, adding to 1) and the split of that game's team
#       targets -> full distribution of each player's targets, linked to game script and
#       team volume.
#    4. Validation on held-out seasons, a leakage test and an equivalence test.
#
#  TWO FORECASTS PER PLAYER-GAME
#    before inactives (B): who plays is uncertain (the weekly run; what you bet before
#                          inactives)
#    actives known (A):    history only - the players who actually played; isolates the
#                          share model from availability
#
#  RUN (after build_features.py, model_game_sim.py, model_pass_volume.py)
#    .venv\Scripts\python.exe model_target_share.py              full history + upcoming
#    .venv\Scripts\python.exe model_target_share.py --upcoming   upcoming games only (weekly)
#    .venv\Scripts\python.exe model_target_share.py --leakage-test 2025-9
#    .venv\Scripts\python.exe model_target_share.py --equivalence-test 2026-12
#    Needs: pip install lightgbm scipy
#
#  OUTPUT (data/share/)
#    player_targets.parquet     one row per player-game: availability, mean/sd, PMFs (A and B)
#    share_sims_<season>.npz    500 simulated games per team-game, player targets per path
#                               (aligned with the Phase 3/4 paths), for the later phases
#    share_params.json, validation_report.txt, upcoming_report.txt
# =============================================================================

import argparse
import warnings
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, digamma, gammaln

import model_game_sim as gs
import model_pass_volume as pv

HERE = Path(__file__).resolve().parent
NFLV = HERE / "data" / "raw" / "nflverse"
FEAT = HERE / "data" / "features"
SIM = HERE / "data" / "sim"
VOL = HERE / "data" / "volume"
OUT = HERE / "data" / "share"
FIRST_SEASON = 2016
WINDOW_SEASONS = 3
POSITIONS = ["WR", "TE", "RB"]
PMF_MAX = 40                     # player targets 0..40
KEEP_PATHS = 500                 # Phase 3/4 stored paths
R_DRAWS = 20                     # share draws per stored path (500 x 20 = 10,000 per team-game)
GLM_LAMBDA = 1.0                 # ridge penalty on standardised GLM coefficients
GBM_PARAMS = {"learning_rate": 0.015, "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1,
              "deterministic": True, "force_row_wise": True, "seed": 7}
GBM_ROUNDS = 800                 # chosen on 2019-2021 (250-800 rounds and 0.015-0.03 learning rates tried)
AVAIL_PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100,
                "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
                "verbose": -1, "deterministic": True, "force_row_wise": True, "seed": 7}
AVAIL_ROUNDS = 300
SURE = 0.985                     # availability above this (or below 1 - this) is treated as certain
MAX_ENUM = 7                     # enumerate all appear/sit combinations of up to 2^7 uncertain players
LOG = []
warnings.filterwarnings("ignore", message="Sortedness of columns")


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def lgb_module():
    import lightgbm
    return lightgbm


# ============================================================================ 1. data
def script_table(cutoff=None):
    """Realised game script per team-game: share of the team's plays run while trailing by 9+
    in the second half (f_trail9) and leading by 9+ (f_lead9) - the same buckets Phase 3 stores
    for every simulated game, so the model can be conditioned on each simulated script."""
    if cutoff is not None:
        orig = gs.build_drives
        gs.build_drives = lambda: orig().filter(pl.col("gameday") < cutoff)
        try:
            bt = pv.bucket_table()
        finally:
            gs.build_drives = orig
    else:
        bt = pv.bucket_table()
    tot = bt.group_by("game_id", "team").agg(pl.col("n").sum().alias("_all"))
    part = lambda b, nm: bt.filter(pl.col("b") == b).group_by("game_id", "team").agg(pl.col("n").sum().alias(nm))
    s = (tot.join(part(TRAIL9_BUCKET, "_t"), on=["game_id", "team"], how="left")
         .join(part(LEAD9_BUCKET, "_l"), on=["game_id", "team"], how="left").fill_null(0))
    return s.select("game_id", "team", (pl.col("_t") / pl.col("_all")).alias("f_trail9"),
                    (pl.col("_l") / pl.col("_all")).alias("f_lead9"))


_mb = len(gs.MARGIN_EDGES) + 1
TRAIL9_BUCKET = 1 * _mb + 0      # phase "late", margin <= -9
LEAD9_BUCKET = 1 * _mb + _mb - 1  # phase "late", margin >= 9


def injuries():
    files = sorted((NFLV / "injuries").glob("*.parquet"))
    inj = pl.concat([pl.read_parquet(f, columns=["season", "week", "gsis_id", "report_status", "practice_status"])
                     for f in files], how="diagonal_relaxed")
    return (inj.with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
            .unique(["season", "week", "gsis_id"]).with_columns(
                pl.col("report_status").fill_null("None").alias("rs"),
                pl.when(pl.col("practice_status").str.contains("(?i)did not")).then(pl.lit("DNP"))
                .when(pl.col("practice_status").str.contains("(?i)limited")).then(pl.lit("LP"))
                .when(pl.col("practice_status").str.contains("(?i)full")).then(pl.lit("FP"))
                .otherwise(pl.lit("none")).alias("ps")).select("season", "week", "gsis_id", "rs", "ps"))


PLAYER_COLS = ["tshare_h3", "tshare_h8", "tshare_h20", "tprr_h3", "tprr_h8", "tprr_h20", "rpart_h3", "rpart_h8",
               "rpart_h20", "snap_h3", "snap_h8", "eff_games_h3", "eff_games_h8", "career_games", "games_with_team",
               "weeks_since_last_game", "season_games", "targets_last", "routes_last", "years_since_draft",
               "draft_pick", "draft_tier", "adot_h8", "catch_rate_h8", "rz_tshare_of_own_h8", "deep_rate_h8",
               "tshare_sd_h8", "tprr_sd_h8", "rpart_sd_h8", "new_team", "player_name", "position"]
TEAM_COLS = ["adj_tshare_wr_pred", "adj_tshare_te_pred", "adj_tshare_rb_pred", "qb_epa_db", "qb_changed", "spread",
             "implied_team_total"]


def prepare(cutoff=None, through=None):
    """Everything the model needs, as of a date. cutoff (leakage test): outcomes of games on or
    after it are deleted, and games after `through` (the end of the test week) are dropped."""
    pg = pl.read_parquet(FEAT / "player_games.parquet")
    games = pl.read_parquet(FEAT / "games.parquet")
    if cutoff is not None:
        pg = pg.filter(pl.col("gameday") <= through)
        games = games.filter(pl.col("gameday") <= through)
        late = pl.col("gameday") >= cutoff
        pg = pg.with_columns([pl.when(late).then(None).otherwise(pl.col(c)).alias(c)
                              for c in ("targets", "team_targets", "receptions", "routes", "offense_snaps", "offense_pct")])
        # the week's games keep their place in the schedule (their roster is known before kickoff);
        # only what happened in them is deleted
    script = script_table(cutoff)
    inj = injuries()
    pg = pg.with_columns((pl.col("game_id") + "_" + pl.col("team")).alias("tg"),
                         pl.col("new_team").cast(pl.Float64), pl.col("qb_changed").cast(pl.Float64))
    # team schedule (played and upcoming) and each team-game's recent teammates
    tgames = pl.concat([games.select("game_id", "season", "week", "gameday", "wi", "played", pl.col(c).alias("team"))
                        for c in ("home_team", "away_team")]).sort("team", "gameday", "game_id")
    tgames = tgames.with_columns(pl.int_range(pl.len()).over("team").alias("k"),
                                 (pl.col("game_id") + "_" + pl.col("team")).alias("tg"))
    app = (pg.filter(pl.col("played")).select("tg", "gsis_id", "position", "tshare_post_game")
           .join(tgames.select("tg", "team", "k"), on="tg"))
    recent = pl.concat([app.select("team", (pl.col("k") + j).alias("k"), "gsis_id", "position", "tshare_post_game",
                                   pl.col("k").alias("_src")) for j in (1, 2, 3)])
    recent = (recent.sort("_src").group_by("team", "k", "gsis_id").agg(pl.col("position").last(),
                                                                         pl.col("tshare_post_game").last())
              .join(tgames.select("team", "k", "tg"), on=["team", "k"]).select("tg", "gsis_id", "position",
                                                                                 pl.col("tshare_post_game").alias("rshare")))
    cand = candidates(pg, games, tgames, inj)
    return {"pg": pg, "games": games, "tgames": tgames, "script": script, "recent": recent, "cand": cand}


def candidates(pg, games, tgames, inj):
    """Every player who might play in each team-game, with his pregame features.
    History: the weekly roster (ACT or INA = the 53-man roster before game day) - a player who
    did not play gets the features of his previous game (stale by one game; only used for the
    before-inactives forecast). Upcoming: the rows build_features made for the active roster."""
    rw = pl.concat([pl.read_parquet(f, columns=["season", "week", "team", "gsis_id", "position", "status"])
                    for f in sorted((NFLV / "rosters_weekly").glob("*.parquet"))], how="diagonal_relaxed")
    rw = (rw.with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32),
                          pl.when(pl.col("position") == "FB").then(pl.lit("RB")).otherwise(pl.col("position")).alias("position"))
          .filter(pl.col("position").is_in(POSITIONS) & pl.col("status").is_in(["ACT", "INA"]) & pl.col("gsis_id").is_not_null())
          .unique(["season", "week", "team", "gsis_id"]))
    hist_tg = tgames.filter(pl.col("played"))
    U = rw.join(hist_tg.select("season", "week", "team", "game_id", "tg", "gameday", "wi"), on=["season", "week", "team"])
    up = pg.filter(~pl.col("played")).select("game_id", "tg", "team", "gsis_id", "season", "week", "gameday", "wi")
    U = pl.concat([U.select("game_id", "tg", "team", "gsis_id", "season", "week", "gameday", "wi"), up], how="diagonal_relaxed")
    U = U.unique(["tg", "gsis_id"])
    rows = pg.select(["tg", "gsis_id", "played", "targets", "team_targets", "wi"] + PLAYER_COLS + TEAM_COLS
                     + ["adj_pos_tshare_oppdef"])
    # players present in the row table for this game (appeared, or upcoming rows)
    here = U.join(rows.drop("wi"), on=["tg", "gsis_id"], how="inner").with_columns(pl.lit(False).alias("stale"))
    # history: rostered but did not play -> previous appearance's features (as of that game)
    miss = U.join(rows.select("tg", "gsis_id"), on=["tg", "gsis_id"], how="anti")
    prevrows = (pg.filter(pl.col("played")).select(["gsis_id", "wi", "targets", "routes_best", "season"] + PLAYER_COLS)
                .rename({"wi": "wi_prev", "targets": "_tg_prev", "routes_best": "_rt_prev", "season": "_s_prev"}).sort("wi_prev"))
    st = miss.sort("wi").join_asof(prevrows, left_on="wi", right_on="wi_prev", by="gsis_id", strategy="backward",
                                   allow_exact_matches=False)
    st = st.filter(pl.col("wi_prev").is_not_null()).with_columns(
        (pl.col("wi") - pl.col("wi_prev")).cast(pl.Float64).alias("weeks_since_last_game"),
        (pl.col("career_games") + 1).alias("career_games"),
        pl.when(pl.col("_s_prev") == pl.col("season")).then(pl.col("season_games") + 1).otherwise(0).alias("season_games"),
        (pl.col("games_with_team") + 1).alias("games_with_team"),
        pl.col("_tg_prev").alias("targets_last"), pl.col("_rt_prev").alias("routes_last"),
        pl.lit(False).alias("played"), pl.lit(True).alias("stale"))
    team_game = (pg.select(["tg"] + TEAM_COLS).unique("tg"))
    pos_opp = pg.select("tg", "position", "adj_pos_tshare_oppdef").unique(["tg", "position"])
    st = (st.drop([c for c in st.columns if c.startswith("_") or c == "wi_prev"])
          .join(team_game, on="tg", how="left").join(pos_opp, on=["tg", "position"], how="left"))
    C = pl.concat([here, st], how="diagonal_relaxed").filter(pl.col("position").is_in(POSITIONS))
    C = C.join(inj, on=["season", "week", "gsis_id"], how="left").with_columns(
        pl.col("rs").fill_null("None"), pl.col("ps").fill_null("none"))
    C = C.with_columns(
        (pl.col("rs") == "Questionable").cast(pl.Float64).alias("inj_q"),
        (pl.col("ps") == "DNP").cast(pl.Float64).alias("prac_dnp"),
        (pl.col("ps") == "LP").cast(pl.Float64).alias("prac_lp"))
    C = C.join(avail_features(C, pg, tgames), on=["tg", "gsis_id"], how="left")
    return C.sort("tg", "gsis_id")


def avail_features(C, pg, tgames):
    """Availability inputs, known before inactives: appeared in the team's previous game, weeks
    since last appearance, recent snap rate, depth at the position, report and practice status."""
    hist = (pg.filter(pl.col("played")).select("gsis_id", "wi", "team", pl.col("offense_pct").fill_null(0).alias("_pct"))
            .sort("gsis_id", "wi").with_columns(pl.col("_pct").ewm_mean(half_life=3).over("gsis_id").alias("_pct_ewm"),
                                                pl.int_range(1, pl.len() + 1).over("gsis_id").alias("_n_app")))
    prev_team = (tgames.filter(pl.col("played")).sort("team", "wi").select("team", pl.col("wi").alias("_wi_t")))
    D = C.select("tg", "gsis_id", "team", "wi", "position", "tshare_h8").sort("wi").join_asof(
        hist.rename({"wi": "_wi_last", "team": "_team_last"}).sort("_wi_last"), left_on="wi", right_on="_wi_last",
        by="gsis_id", strategy="backward", allow_exact_matches=False)
    D = D.sort("wi").join_asof(prev_team.sort("_wi_t"), left_on="wi", right_on="_wi_t", by="team", strategy="backward",
                               allow_exact_matches=False)
    D = D.with_columns(
        ((pl.col("_wi_last") == pl.col("_wi_t")) & (pl.col("_team_last") == pl.col("team"))).fill_null(False).cast(pl.Float64).alias("av_prev_game"),
        (pl.col("wi") - pl.col("_wi_last")).fill_null(99).clip(0, 99).cast(pl.Float64).alias("av_wks_since"),
        pl.col("_pct").fill_null(0).alias("av_last_pct"), pl.col("_pct_ewm").fill_null(0).alias("av_pct_ewm"),
        pl.col("_n_app").fill_null(0).cast(pl.Float64).log1p().alias("av_l_napp"),
        (pl.col("_team_last") != pl.col("team")).fill_null(True).cast(pl.Float64).alias("av_new"))
    # ties (e.g. players with no snaps yet) share a rank, so the result never depends on row order
    D = D.with_columns(pl.col("av_pct_ewm").rank("min", descending=True).over(["tg", "position"]).cast(pl.Float64).alias("av_depth"),
                       pl.len().over(["tg", "position"]).cast(pl.Float64).alias("av_npos"))
    cols = ["av_prev_game", "av_wks_since", "av_last_pct", "av_pct_ewm", "av_l_napp", "av_new", "av_depth", "av_npos"]
    return D.select(["tg", "gsis_id"] + cols)


# ============================================================================ 2. team context and design
def team_context(F, recent):
    """Columns that depend on WHO PLAYS. F: player rows grouped by 'grp' (one group = one team-game
    under one appear/sit scenario; every row is a player who plays in it)."""
    tot = F.group_by("grp").agg(pl.col("tshare_h8").sum().alias("active_tshare_sum"),
                                (pl.col("position") == "WR").sum().cast(pl.Float64).alias("active_wr"),
                                (pl.col("position") == "TE").sum().cast(pl.Float64).alias("active_te"),
                                (pl.col("position") == "RB").sum().cast(pl.Float64).alias("active_rb"))
    # vacated: recent teammates (played in one of the team's previous 3 games) not playing here
    grp_tg = F.select("grp", "tg").unique()
    r = grp_tg.join(recent, on="tg").join(F.select("grp", "gsis_id"), on=["grp", "gsis_id"], how="anti")
    vac = r.group_by("grp", "position").agg(pl.col("rshare").fill_null(0).sum().alias("_v"))
    F = F.join(vac.rename({"position": "_vpos"}).filter(pl.col("_vpos") == "WR").select("grp", pl.col("_v").alias("vac_WR")), on="grp", how="left") \
         .join(vac.rename({"position": "_vpos"}).filter(pl.col("_vpos") == "TE").select("grp", pl.col("_v").alias("vac_TE")), on="grp", how="left") \
         .join(vac.rename({"position": "_vpos"}).filter(pl.col("_vpos") == "RB").select("grp", pl.col("_v").alias("vac_RB")), on="grp", how="left") \
         .join(tot, on="grp", how="left").with_columns(pl.col("vac_WR", "vac_TE", "vac_RB").fill_null(0))
    same = (pl.when(pl.col("position") == "WR").then(pl.col("vac_WR")).when(pl.col("position") == "TE")
            .then(pl.col("vac_TE")).otherwise(pl.col("vac_RB")))
    return F.with_columns(same.alias("vac_same"),
                          (pl.col("vac_WR") + pl.col("vac_TE") + pl.col("vac_RB")).alias("vac_total")).with_columns(
        (pl.col("vac_total") - pl.col("vac_same")).alias("vac_other"),
        (pl.col("tshare_h8") / pl.col("active_tshare_sum")).alias("tshare_h8_renorm"),
        pl.col("tshare_h8").rank("min", descending=True).over(["grp", "position"]).cast(pl.Float64).alias("rank_pos"),
        pl.col("tshare_h8").rank("min", descending=True).over("grp").cast(pl.Float64).alias("rank_all"),
        (pl.col("tshare_h8").log() - pl.col("tshare_h8").max().over("grp").log()).alias("gap_top"),
        pl.len().over(["grp", "position"]).cast(pl.Float64).alias("n_pos"),
        (pl.col("tshare_h8").log() - pl.col("tshare_h8").max().over(["grp", "position"]).log()).alias("gap_top_pos"),
    ).sort("grp", "gsis_id")


EPS = 1e-4
GLM_COLS = ["l_ts3", "l_ts8", "l_ts20", "l_tprr8", "l_rp3", "l_rp8", "l_rp20", "l_sn3", "is_te", "is_rb", "l_eff8",
            "l_career", "l_gwt", "new_team", "l_gap", "first_season_game", "l_tlast", "l_teampos", "opp_pos", "dt_R1",
            "dt_R2-3", "dt_R4-7", "ts8_te", "ts8_rb", "ts8_eff", "ts8_qbch", "ts8_vac", "ts8_new", "rp_trend",
            "inj_q", "prac_dnp", "prac_lp"]
SCRIPT_COLS = ["trail_ts8", "trail_rb", "trail_te", "lead_ts8", "lead_rb"]
GBM_COLS = ["tshare_h3", "tshare_h8", "tshare_h20", "tprr_h3", "tprr_h8", "tprr_h20", "rpart_h3", "rpart_h8", "rpart_h20",
            "snap_h3", "snap_h8", "eff_games_h3", "eff_games_h8", "career_games", "games_with_team", "weeks_since_last_game",
            "season_games", "targets_last", "routes_last", "years_since_draft", "draft_pick", "adot_h8", "catch_rate_h8",
            "rz_tshare_of_own_h8", "deep_rate_h8", "tshare_sd_h8", "tprr_sd_h8", "rpart_sd_h8", "vac_total",
            "active_tshare_sum", "active_wr", "active_te", "active_rb", "tshare_h8_renorm", "adj_tshare_wr_pred",
            "adj_tshare_te_pred", "adj_tshare_rb_pred", "adj_pos_tshare_oppdef", "qb_epa_db", "qb_changed", "spread",
            "implied_team_total", "new_team", "vac_same", "vac_other", "rank_pos", "rank_all", "gap_top", "n_pos",
            "gap_top_pos", "pos_code"]


def design(F):
    """GLM design (log shares and rates, role, career stage, team and opponent tendency for the
    position, injury flags), the script interaction columns, and the GBM matrix."""
    L = lambda c: pl.col(c).clip(EPS, 1.0).log()
    pos = pl.col("position")
    d = F.with_columns(
        L("tshare_h3").alias("l_ts3"), L("tshare_h8").alias("l_ts8"), L("tshare_h20").alias("l_ts20"),
        L("tprr_h8").alias("l_tprr8"), L("rpart_h3").alias("l_rp3"), L("rpart_h8").alias("l_rp8"),
        L("rpart_h20").alias("l_rp20"), L("snap_h3").alias("l_sn3"),
        (pos == "TE").cast(pl.Float64).alias("is_te"), (pos == "RB").cast(pl.Float64).alias("is_rb"),
        pl.col("eff_games_h8").fill_null(0).log1p().alias("l_eff8"),
        pl.col("career_games").fill_null(0).log1p().alias("l_career"),
        pl.col("games_with_team").fill_null(0).log1p().alias("l_gwt"),
        pl.col("new_team").fill_null(0).alias("new_team"),
        (pl.col("weeks_since_last_game").fill_null(1).clip(1, 20) - 1).log1p().alias("l_gap"),
        (pl.col("season_games").fill_null(0) == 0).cast(pl.Float64).alias("first_season_game"),
        pl.col("targets_last").fill_null(0).log1p().alias("l_tlast"),
        pl.when(pos == "WR").then(pl.col("adj_tshare_wr_pred")).when(pos == "TE").then(pl.col("adj_tshare_te_pred"))
        .otherwise(pl.col("adj_tshare_rb_pred")).fill_null(0.3).clip(0.01, 1).log().alias("l_teampos"),
        pl.col("adj_pos_tshare_oppdef").fill_null(0).alias("opp_pos"),
        *[(pl.col("draft_tier") == t).cast(pl.Float64).fill_null(0).alias(f"dt_{t}") for t in ("R1", "R2-3", "R4-7")],
        pl.col("position").replace_strict({"WR": 0.0, "TE": 1.0, "RB": 2.0}).alias("pos_code"),
    )
    d = d.with_columns(
        (pl.col("l_ts8") * pl.col("is_te")).alias("ts8_te"), (pl.col("l_ts8") * pl.col("is_rb")).alias("ts8_rb"),
        (pl.col("l_ts8") * pl.col("l_eff8")).alias("ts8_eff"),
        (pl.col("l_ts8") * pl.col("qb_changed").fill_null(0)).alias("ts8_qbch"),
        (pl.col("l_ts8") * pl.col("vac_total")).alias("ts8_vac"), (pl.col("l_ts8") * pl.col("new_team")).alias("ts8_new"),
        (pl.col("l_rp3") - pl.col("l_rp8")).alias("rp_trend"))
    # rounded to 10 decimals: sums taken in a different row order differ in the 16th digit, which
    # must not move a tree split or an optimiser (the leakage and equivalence tests demand exact matches)
    X = np.round(np.nan_to_num(d.select(GLM_COLS).to_numpy().astype(float)), 10)
    # script interactions: multiplied by each game's (or simulated game's) script fractions later
    W = np.round(np.nan_to_num(d.select("l_ts8", "is_rb", "is_te").to_numpy().astype(float)), 10)
    R = np.round(d.select([pl.col(c).cast(pl.Float64) for c in GBM_COLS]).to_numpy(), 10)
    return X, W, R


def script_matrix(W, f_trail, f_lead):
    """[trail*l_ts8, trail*RB, trail*TE, lead*l_ts8, lead*RB]"""
    return np.column_stack([f_trail * W[:, 0], f_trail * W[:, 1], f_trail * W[:, 2], f_lead * W[:, 0], f_lead * W[:, 1]])


# ============================================================================ 3. the share model
def group_index(grp):
    gi = np.unique(grp, return_inverse=True)[1]
    if len(gi) and not (np.diff(gi) >= 0).all():
        raise ValueError("rows must be sorted by group")
    starts = np.r_[0, np.flatnonzero(np.diff(gi)) + 1] if len(gi) else np.zeros(0, dtype=np.int64)
    return gi, starts


def softmax_groups(eta, gi, starts):
    mx = np.maximum.reduceat(eta, starts)[gi]
    e = np.exp(eta - mx)
    return e / np.add.reduceat(e, starts)[gi]


def dm_negloglik(eta, y, gi, starts, log_alpha):
    """Dirichlet-multinomial over the players of each group: shares ~ Dirichlet(alpha * pi),
    targets | shares ~ Multinomial(T, shares), pi = softmax(eta). Returns -loglik and gradients."""
    pi = softmax_groups(eta, gi, starts)
    a = np.exp(log_alpha)
    T = np.add.reduceat(y, starts)
    ap = a * pi
    ll = (gammaln(a) - gammaln(a + T)).sum() + (gammaln(ap + y) - gammaln(ap)).sum()
    g = digamma(ap + y) - digamma(ap)
    s = np.add.reduceat(pi * a * g, starts)[gi]
    d_eta = pi * (a * g - s)
    d_la = (a * (digamma(a) - digamma(a + T))).sum() + (a * pi * g).sum()
    return -ll, -d_eta, -d_la


def fit_glm(X, y, gi, starts, lam=GLM_LAMBDA):
    """Ridge-penalised maximum likelihood (= MAP with a Gaussian prior) on standardised columns,
    by L-BFGS. Always started from the same point, so refits are reproducible."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    P = Z.shape[1]

    def f(th):
        nll, d_eta, d_la = dm_negloglik(Z @ th[:P], y, gi, starts, th[P])
        return nll + 0.5 * lam * th[:P] @ th[:P], np.r_[Z.T @ d_eta + lam * th[:P], d_la]

    th0 = np.r_[np.zeros(P), np.log(50.0)]
    th0[GLM_COLS.index("l_ts8")] = sd[GLM_COLS.index("l_ts8")]
    r = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-7, "ftol": 1e-14})
    return {"beta": r.x[:P], "alpha": float(np.exp(r.x[P])), "mu": mu, "sd": sd}


def glm_eta(g, X):
    return ((X - g["mu"]) / g["sd"]) @ g["beta"]


def fit_gbm(R, base, y, gi, starts, alpha):
    """Gradient boosting of a correction to the GLM score, with the Dirichlet-multinomial
    gradient as a custom objective (Hessian: the multinomial information, scaled for the
    Dirichlet's extra spread)."""
    lgb = lgb_module()
    T = np.add.reduceat(y, starts)[gi]

    def obj(preds, ds):
        eta = base + preds
        pi = softmax_groups(eta, gi, starts)
        _, d_eta, _ = dm_negloglik(eta, y, gi, starts, np.log(alpha))
        return d_eta, np.maximum(T * pi * (1 - pi) * (1 + alpha) / (T + alpha), 1e-6)

    ds = lgb.Dataset(R, label=y, free_raw_data=False, categorical_feature=[GBM_COLS.index("pos_code")],
                     params={"verbose": -1})
    return lgb.train(dict(GBM_PARAMS, objective=obj, num_threads=int(os.environ.get("SHARE_THREADS", "2"))),
                     ds, num_boost_round=GBM_ROUNDS)


def fit_share(H):
    """One fit of the share model on training rows H (sorted by grp)."""
    X, W, R = design(H)
    Xs = np.column_stack([X, script_matrix(W, H["f_trail9"].to_numpy(), H["f_lead9"].to_numpy())])
    y = H["targets"].to_numpy().astype(float)
    gi, starts = group_index(H["grp"].to_numpy())
    glm = fit_glm(Xs, y, gi, starts)
    bst = fit_gbm(R, glm_eta(glm, Xs), y, gi, starts, glm["alpha"])
    return {"glm": glm, "gbm": bst}


def share_eta(model, X, W, R, f_trail=None, f_lead=None):
    """Score without the script part (script added per simulated game), and the script weights."""
    g = model["glm"]
    P = X.shape[1]
    b, mu, sd = g["beta"], g["mu"], g["sd"]
    eta0 = ((X - mu[:P]) / sd[:P]) @ b[:P] + model["gbm"].predict(R, raw_score=True)
    ws = b[P:] / sd[P:]                                  # per unit of each script column (constants cancel in the softmax)
    if f_trail is not None:
        eta0 = eta0 + script_matrix(W, f_trail, f_lead) @ ws
    return eta0, ws


def alpha_of(pi, is_te, is_rb, c):
    lp = np.log(np.clip(pi, 1e-5, 1))
    return np.exp(c[0] + c[1] * lp + c[2] * lp ** 2 + c[3] * is_te + c[4] * is_rb)


def fit_alpha_function(H):
    """Player-specific dispersion, fitted on OUT-OF-FOLD shares (each training season predicted by a
    model fitted on the other two), so the spread is judged on forecasts, not on fitted values.
    Marginal of the Dirichlet-multinomial for one player = beta-binomial(T, alpha*pi, alpha*(1-pi))."""
    seasons = sorted(H["season"].unique().to_list())
    # folds = training seasons; with a single season (2017's window), its odd and even weeks
    fold = pl.col("season") if len(seasons) >= 2 else pl.col("week") % 2
    H = H.with_columns(fold.alias("_fold"))
    oof = []
    for k in sorted(H["_fold"].unique().to_list()):
        tr, te = H.filter(pl.col("_fold") != k), H.filter(pl.col("_fold") == k)
        if tr.height == 0 or te.height == 0:
            continue
        m = fit_share(tr)
        X, W, R = design(te)
        eta, _ = share_eta(m, X, W, R, te["f_trail9"].to_numpy(), te["f_lead9"].to_numpy())
        gi, starts = group_index(te["grp"].to_numpy())
        oof.append(te.select("targets", "position", "grp").with_columns(pl.Series("pi", softmax_groups(eta, gi, starts))))
    O = pl.concat(oof)
    gi, starts = group_index(O.sort("grp")["grp"].to_numpy())
    O = O.sort("grp")
    y = O["targets"].to_numpy().astype(float)
    T = np.add.reduceat(y, starts)[gi]
    pi = np.clip(O["pi"].to_numpy(), 1e-5, 0.999)
    te_, rb_ = (O["position"] == "TE").to_numpy().astype(float), (O["position"] == "RB").to_numpy().astype(float)

    def nll(c):
        a = alpha_of(pi, te_, rb_, c)
        return -(gammaln(T + 1) - gammaln(y + 1) - gammaln(T - y + 1) + betaln(y + a * pi, T - y + a * (1 - pi))
                 - betaln(a * pi, a * (1 - pi))).sum()

    r0 = minimize_scalar(lambda la: nll([la, 0, 0, 0, 0]), bounds=(1, 7), method="bounded")
    r = minimize(nll, np.array([r0.x, 0, 0, 0, 0]), method="Nelder-Mead",
                 options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-6})
    return [float(v) for v in r.x], float(np.exp(r0.x))


# ============================================================================ 4. availability
AV_COLS = ["av_prev_game", "av_wks_since", "av_last_pct", "av_pct_ewm", "av_l_napp", "av_new", "av_depth", "av_npos",
           "week", "rs_code", "ps_code", "pos_code"]


def avail_matrix(C):
    return np.round(C.with_columns(
        pl.col("rs").replace_strict({"None": 0.0, "Questionable": 1.0, "Doubtful": 2.0, "Out": 3.0}, default=0.0).alias("rs_code"),
        pl.col("ps").replace_strict({"none": 0.0, "FP": 1.0, "LP": 2.0, "DNP": 3.0}, default=0.0).alias("ps_code"),
        pl.col("position").replace_strict({"WR": 0.0, "TE": 1.0, "RB": 2.0}).alias("pos_code"),
        pl.col("week").cast(pl.Float64)).select(AV_COLS).to_numpy().astype(float), 10)


def fit_availability(A):
    """Boosted classifier for 'plays', then a logistic recalibration fitted on out-of-fold
    predictions (each training season predicted by a model fitted on the others). Out -> 0;
    Doubtful -> its observed rate in the training seasons."""
    lgb = lgb_module()
    cats = [AV_COLS.index(c) for c in ("rs_code", "ps_code", "pos_code")]
    X, y = avail_matrix(A), A["appeared"].cast(pl.Float64).to_numpy()
    s = A["season"].to_numpy()
    oof = np.full(len(y), np.nan)
    for k in np.unique(s):
        if (s != k).sum() == 0:
            continue
        b = lgb.train(dict(AVAIL_PARAMS, num_threads=2), lgb.Dataset(X[s != k], y[s != k], categorical_feature=cats), AVAIL_ROUNDS)
        oof[s == k] = b.predict(X[s == k])
    ok = ~np.isnan(oof)
    z = np.log(np.clip(oof[ok], 1e-4, 1 - 1e-4) / (1 - np.clip(oof[ok], 1e-4, 1 - 1e-4)))

    def nll(ab):
        p = 1 / (1 + np.exp(-(ab[0] * z + ab[1])))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(y[ok] * np.log(p) + (1 - y[ok]) * np.log(1 - p)).sum()

    ab = minimize(nll, [1.0, 0.0], method="Nelder-Mead").x if ok.sum() > 100 else np.array([1.0, 0.0])
    full = lgb.train(dict(AVAIL_PARAMS, num_threads=2), lgb.Dataset(X, y, categorical_feature=cats), AVAIL_ROUNDS)
    doubt = A.filter(pl.col("rs") == "Doubtful")["appeared"].cast(pl.Float64).mean()
    return {"gbm": full, "platt": [float(ab[0]), float(ab[1])], "doubtful": float(doubt if doubt is not None else 0.02)}


def predict_availability(m, C):
    p = m["gbm"].predict(avail_matrix(C))
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    p = 1 / (1 + np.exp(-(m["platt"][0] * z + m["platt"][1])))
    rs = C["rs"].to_numpy()
    p = np.where(rs == "Out", 0.0, np.where(rs == "Doubtful", m["doubtful"], p))
    return p


# ============================================================================ 5. simulation
def load_paths(seasons):
    """team-game key -> (team targets per path (500,), script fractions per path (500, 2))."""
    out = {}
    for s in seasons:
        p3 = {}
        for name in (f"sims_{s}.npz", f"sims_upcoming_{s}.npz"):
            f = SIM / name
            if f.exists():
                with np.load(f) as z:
                    gid, bpl = z["game_id"], z["bplays"]
                for i, g in enumerate(gid):
                    p3[str(g)] = bpl[i]
        for name in (f"volume_sims_{s}.npz", f"volume_sims_upcoming_{s}.npz"):
            f = VOL / name
            if not f.exists():
                continue
            with np.load(f) as z:
                keys, tg = z["key"], z["targets"]
            for i, k in enumerate(keys):
                k = str(k)
                g, team = k.rsplit("_", 1)
                if g not in p3:
                    continue
                home = g.split("_")[3] == team
                b = p3[g][:, 0 if home else 1, :].astype(float)                       # (500, 15)
                tot = np.maximum(b.sum(1), 1.0)
                out[k] = (tg[i].astype(np.int64), np.column_stack([b[:, TRAIL9_BUCKET] / tot, b[:, LEAD9_BUCKET] / tot]))
    return out


def moment_matched_gamma(pi, alpha, rng):
    """Shares for many simulated games at once (rows), adding to 1, whose means are pi and whose
    spreads match each player's beta-binomial dispersion alpha_i:
    independent gammas with means m_i and variances v_i, then normalised. v solves the delta-method
    variance equations; m corrects the ratio's second-order bias."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = pi * (1 - pi) / (alpha + 1)
        d = np.maximum(1 - 2 * pi, 0.05)
        u = pi ** 2
        td, ud = t / d, u / d
        v = td - ud * td.sum(1, keepdims=True) / (1 + ud.sum(1, keepdims=True))
        v = np.where(pi > 0, np.maximum(v, 0.05 * t + 1e-12), 0.0)
        V = v.sum(1, keepdims=True)
        m = np.where(pi > 0, np.maximum(pi - (pi * V - v), 0.25 * pi), 0.0)
        k = np.where(pi > 0, m ** 2 / np.maximum(v, 1e-12), 0.0)
        th = np.where(pi > 0, v / np.maximum(m, 1e-12), 1.0)
    G = rng.gamma(np.where(k > 0, k, 1.0), th) * (k > 0)
    S = G.sum(1, keepdims=True)
    return np.where(S > 0, G / np.where(S > 0, S, 1.0), 0.0)


_LF = gammaln(np.arange(400) + 1.0)


def binom_pmfs(T, p, present, top=PMF_MAX):
    """Rao-Blackwellised PMFs: for each player, the average over simulated games s of the
    Binomial(T_s, share_s) PMF - the exact marginal of the multinomial split, so tails are smooth
    without any kernel. Returns (unconditional, conditional on playing), each (players, top+1)."""
    k = np.arange(top + 1)
    T = np.minimum(T, 399).astype(np.int64)
    Tk = T[:, None] - k[None, :]                                                     # (S, K)
    valid = Tk >= 0
    comb = np.where(valid, _LF[T][:, None] - _LF[k][None, :] - _LF[np.maximum(Tk, 0)], -np.inf)   # (S, K)
    lp = np.log(np.clip(p, 1e-300, 1.0))[:, :, None]                                  # (S, P, 1)
    lq = np.log(np.clip(1 - p, 1e-300, 1.0))[:, :, None]
    lpm = comb[:, None, :] + k[None, None, :] * lp + np.maximum(Tk, 0)[:, None, :] * lq
    pm = np.where(valid[:, None, :], np.exp(lpm), 0.0)
    pm[:, :, 0] = np.where(p <= 0, 1.0, pm[:, :, 0])                                  # a player who sits: 0 targets
    pm[:, :, 1:] = np.where((p <= 0)[:, :, None], 0.0, pm[:, :, 1:])
    allp = pm.mean(0)
    w = present.astype(float)
    cond = (pm * w[:, :, None]).sum(0) / np.maximum(w.sum(0), 1)[:, None]
    cond[w.sum(0) == 0, 0] = 1.0
    norm = lambda a: a / np.maximum(a.sum(1, keepdims=True), 1e-300)
    return norm(allp), norm(cond)


def scenarios(p):
    """Appear/sit scenarios for one team-game: certain players fixed; up to 2^MAX_ENUM combinations
    of uncertain ones enumerated with their probabilities (independent), else 512 sampled."""
    n = len(p)
    unc = np.flatnonzero((p > 1 - SURE) & (p < SURE))
    base = p >= SURE
    if len(unc) <= MAX_ENUM:
        combos = np.array(np.meshgrid(*[[0, 1]] * len(unc), indexing="ij")).reshape(len(unc), -1).T if len(unc) else np.zeros((1, 0))
        prob = np.prod(np.where(combos == 1, p[unc], 1 - p[unc]), axis=1) if len(unc) else np.ones(1)
    else:
        r = np.random.default_rng(0).random((512, len(unc))) < p[unc]
        combos, cnt = np.unique(r.astype(int), axis=0, return_counts=True)
        prob = cnt / cnt.sum()
    M = np.repeat(base[None, :], len(combos), axis=0)
    M[:, unc] = combos.astype(bool)
    keep = M.any(1)
    M, prob = M[keep], prob[keep]
    return M, prob / prob.sum()


def simulate_team_games(model, C_all, recent, paths, rng_seed_base, mode):
    """Player target distributions for a set of team-games. mode 'A': C_all rows are the actual
    actives (p=1). mode 'B': C_all rows are all candidates with availability p."""
    rows, stores = [], {}
    if C_all.height == 0:
        return rows, stores
    # build every scenario's player rows in one frame
    parts, scen_meta = [], []
    for tgk, C in C_all.group_by("tg", maintain_order=True):
        tgk = tgk[0]
        if tgk not in paths:
            continue
        p = C["p_appear"].to_numpy()
        M, prob = scenarios(p)
        scen_meta.append((tgk, C, M, prob))
        for j in range(len(M)):
            parts.append(C.filter(pl.Series(M[j])).with_columns(pl.lit(f"{tgk}|{j:04d}").alias("grp")))
    if not parts:
        return rows, stores
    F = team_context(pl.concat(parts, how="diagonal_relaxed"), recent)
    X, W, R = design(F)
    eta0, ws = share_eta(model, X, W, R)
    F = F.with_columns(pl.Series("eta0", eta0), pl.Series("_w0", W[:, 0]), pl.Series("_w1", W[:, 1]), pl.Series("_w2", W[:, 2]))
    by_grp = F.partition_by("grp", as_dict=True)
    c = model["alpha_c"]
    for tgk, C, M, prob in scen_meta:
        T_path, scr = paths[tgk]
        n_c = C.height
        ids = C["gsis_id"].to_list()
        pos_of = {g: i for i, g in enumerate(ids)}
        S = len(M)
        # per scenario: score and script weights per candidate (a player who sits: -inf)
        E0 = np.full((S, n_c), -np.inf)
        WT = np.zeros((S, n_c))
        WL = np.zeros((S, n_c))
        for j in range(S):
            sj = by_grp[(f"{tgk}|{j:04d}",)]
            ix = np.array([pos_of[g] for g in sj["gsis_id"].to_list()])
            E0[j, ix] = sj["eta0"].to_numpy()
            w0, w1, w2 = sj["_w0"].to_numpy(), sj["_w1"].to_numpy(), sj["_w2"].to_numpy()
            WT[j, ix] = w0 * ws[0] + w1 * ws[1] + w2 * ws[2]
            WL[j, ix] = w0 * ws[3] + w1 * ws[4]
        rng = np.random.default_rng((rng_seed_base + zlib.crc32(f"{tgk}{mode}".encode())) % (2 ** 32))
        Pn = len(T_path)
        sc = rng.choice(S, size=(Pn, R_DRAWS), p=prob)                                  # scenario per simulated game
        Tn = np.repeat(T_path[:, None], R_DRAWS, axis=1).reshape(-1)
        ft = np.repeat(scr[:, 0:1], R_DRAWS, axis=1).reshape(-1)
        fl = np.repeat(scr[:, 1:2], R_DRAWS, axis=1).reshape(-1)
        scf = sc.reshape(-1)
        eta = E0[scf] + ft[:, None] * WT[scf] + fl[:, None] * WL[scf]
        # near-certain players (availability >= SURE) are not enumerated as scenarios; each simulated
        # game drops them with their small chance of sitting, and their share passes to the others
        pc = C["p_appear"].to_numpy()
        near = (pc >= SURE) & (pc < 1.0)
        if near.any():
            sit = rng.random((eta.shape[0], n_c)) >= pc[None, :]
            sit &= near[None, :]
            sit &= (np.isfinite(eta) & ~sit).any(1, keepdims=True)          # never leave a game with nobody
            eta = np.where(sit, -np.inf, eta)
        mx = np.max(eta, axis=1, keepdims=True)
        e = np.where(np.isfinite(eta), np.exp(eta - mx), 0.0)
        pi = e / e.sum(1, keepdims=True)
        is_te = (C["position"] == "TE").to_numpy().astype(float)
        is_rb = (C["position"] == "RB").to_numpy().astype(float)
        al = alpha_of(np.maximum(pi, 1e-5), is_te[None, :], is_rb[None, :], c)
        shares = moment_matched_gamma(pi, al, rng)
        tg_draw = rng.multinomial(Tn, np.clip(shares, 0, 1) / np.maximum(shares.sum(1, keepdims=True), 1e-12))
        present = np.isfinite(eta)                                                        # (samples, players)
        pm_all, pm_cond = binom_pmfs(Tn, shares, present)
        k = np.arange(PMF_MAX + 1)
        for i in range(n_c):
            pm, pmc = pm_all[i], pm_cond[i]
            rows.append({"tg": tgk, "gsis_id": ids[i], "mode": mode, "p_appear": float(present[:, i].mean()),
                         "p_avail": float(pc[i]),
                         "mean": float((pm * k).sum()), "sd": float(np.sqrt(max((pm * k ** 2).sum() - (pm * k).sum() ** 2, 0))),
                         "mean_if_plays": float((pmc * k).sum()),
                         "share_if_plays": float(shares[present[:, i], i].mean()) if present[:, i].any() else 0.0,
                         "pmf": pm.astype(np.float32).tolist(), "pmf_if_plays": pmc.astype(np.float32).tolist()})
        stores[tgk] = {"ids": ids, "targets": tg_draw.reshape(Pn, R_DRAWS, n_c)[:, 0, :].T.astype(np.int8),
                       "plays": (np.isfinite(E0[sc[:, 0]])).T}
    return rows, stores


# ============================================================================ 6. the walk-forward run
def training_rows(D, s, wk):
    """Appeared players in completed team-games of the window [(s-3, wk), (s, wk)), with the
    team context of who actually played and the actual game script."""
    pg, script = D["pg"], D["script"]
    key = pl.col("season") * 100 + pl.col("week")
    lo = (s - WINDOW_SEASONS) * 100 + (wk if wk is not None else 0)
    hi = s * 100 + (wk if wk is not None else 0)
    H = pg.filter(pl.col("played") & (pl.col("team_targets") > 0) & (key >= lo) & (key < hi)
                  & (pl.col("season") >= FIRST_SEASON) & pl.col("position").is_in(POSITIONS))
    inj = injuries()
    H = (H.join(inj, on=["season", "week", "gsis_id"], how="left")
         .with_columns(pl.col("rs").fill_null("None"), pl.col("ps").fill_null("none"))
         .with_columns((pl.col("rs") == "Questionable").cast(pl.Float64).alias("inj_q"),
                       (pl.col("ps") == "DNP").cast(pl.Float64).alias("prac_dnp"),
                       (pl.col("ps") == "LP").cast(pl.Float64).alias("prac_lp"))
         .with_columns(pl.col("tg").alias("grp")))
    H = team_context(H, D["recent"]).join(script, on=["game_id", "team"], how="left").with_columns(
        pl.col("f_trail9", "f_lead9").fill_null(0)).sort("grp", "gsis_id")
    return H


def availability_rows(D, seasons):
    C = D["cand"].filter(pl.col("season").is_in(list(seasons)))
    tgp = D["tgames"].filter(pl.col("played")).select("tg")
    C = C.join(tgp, on="tg", how="inner")
    app = D["pg"].filter(pl.col("played")).select("tg", "gsis_id", pl.lit(True).alias("appeared"))
    return C.join(app, on=["tg", "gsis_id"], how="left").with_columns(pl.col("appeared").fill_null(False))


def season_start_fits(D, s):
    """Fitted once per season, on the three completed seasons before it (reproducible any week)."""
    H = training_rows(D, s, None)
    alpha_c, alpha_const = fit_alpha_function(H)
    av = fit_availability(availability_rows(D, range(s - WINDOW_SEASONS, s)))
    return alpha_c, alpha_const, av


def _run_serial(seasons, D, upcoming_only=False, keep=True, quiet=False, only_week=None, upto_week=None):
    paths = load_paths(seasons)
    out, stores, params, share_check = [], {}, {}, []
    t0 = time.time()
    for s in seasons:
        tg = D["tgames"].filter((pl.col("season") == s) & pl.col("tg").is_in(list(paths.keys())))
        if upcoming_only:
            tg = tg.filter(~pl.col("played"))
        if only_week is not None:
            tg = tg.filter(pl.col("week") == only_week)
        if upto_week is not None:
            tg = tg.filter(pl.col("week") <= upto_week)
        if tg.height == 0:
            continue
        alpha_c, alpha_const, av = season_start_fits(D, s)
        params[str(s)] = {"alpha_function": alpha_c, "alpha_constant": alpha_const, "availability_platt": av["platt"],
                          "doubtful_rate": av["doubtful"]}
        for wk in sorted(tg["week"].unique().to_list()):
            H = training_rows(D, s, wk)
            model = fit_share(H)
            model["alpha_c"] = alpha_c
            g = model["glm"]
            params[f"{s}-{wk:02d}"] = {"glm_alpha": g["alpha"], "n_train_rows": H.height,
                                       "glm_beta_per_unit": dict(zip(GLM_COLS + SCRIPT_COLS, (g["beta"] / g["sd"]).round(4).tolist()))}
            tw = tg.filter(pl.col("week") == wk)
            Cw = D["cand"].join(tw.select("tg", "played"), on="tg", how="inner", suffix="_tg")
            Cw = Cw.with_columns(pl.Series("p_appear", predict_availability(av, Cw)) if Cw.height else pl.lit(0.0).alias("p_appear"))
            seed = s * 1000 + wk
            rB, sB = simulate_team_games(model, Cw.sort("tg", "gsis_id"), D["recent"], paths, seed, "B")
            rows = rB
            # actives known (history): the players who actually played
            Aw = (D["pg"].filter(pl.col("played") & pl.col("position").is_in(POSITIONS))
                  .join(tw.select("tg"), on="tg", how="inner"))
            if Aw.height:
                inj = injuries()
                Aw = (Aw.join(inj, on=["season", "week", "gsis_id"], how="left")
                      .with_columns(pl.col("rs").fill_null("None"), pl.col("ps").fill_null("none"))
                      .with_columns((pl.col("rs") == "Questionable").cast(pl.Float64).alias("inj_q"),
                                    (pl.col("ps") == "DNP").cast(pl.Float64).alias("prac_dnp"),
                                    (pl.col("ps") == "LP").cast(pl.Float64).alias("prac_lp"),
                                    pl.lit(1.0).alias("p_appear")).sort("tg", "gsis_id"))
                rA, sA = simulate_team_games(model, Aw, D["recent"], paths, seed, "A")
                rows = rows + rA
                # share model alone: given who played, the actual script and the ACTUAL team targets
                Fa = team_context(Aw.with_columns(pl.col("tg").alias("grp")), D["recent"]).join(
                    D["script"], on=["game_id", "team"], how="left").with_columns(pl.col("f_trail9", "f_lead9").fill_null(0)).sort("grp", "gsis_id")
                Fa = Fa.filter(pl.col("team_targets").fill_null(0) > 0)
                if Fa.height:
                    X, W, R = design(Fa)
                    eta, _ = share_eta(model, X, W, R, Fa["f_trail9"].to_numpy(), Fa["f_lead9"].to_numpy())
                    gi, starts = group_index(Fa["grp"].to_numpy())
                    pi = softmax_groups(eta, gi, starts)
                    a = alpha_of(pi, (Fa["position"] == "TE").to_numpy().astype(float),
                                 (Fa["position"] == "RB").to_numpy().astype(float), alpha_c)
                    share_check.append(Fa.select("tg", "gsis_id", "season", "week", "position", "targets",
                                                 "tshare_h8_renorm").with_columns(
                        pl.Series("T", np.add.reduceat(Fa["targets"].to_numpy().astype(float), starts)[gi]),
                        pl.Series("pi", pi), pl.Series("alpha", a), pl.Series("pi_glm", softmax_groups(
                            glm_eta(model["glm"], np.column_stack([X, script_matrix(W, Fa["f_trail9"].to_numpy(), Fa["f_lead9"].to_numpy())])), gi, starts)),
                        pl.lit(model["glm"]["alpha"]).alias("alpha_glm")))
                for k, v in sA.items():
                    stores.setdefault(s, {})[f"A|{k}"] = v
            for k, v in sB.items():
                stores.setdefault(s, {})[f"B|{k}"] = v
            out += rows
            if not quiet:
                print(f"\r  {s} week {wk:>2}: {tw.height} team-games  ({time.time() - t0:.0f}s)", end="", flush=True)
    if not quiet:
        print()
    res = pl.DataFrame(out) if out else pl.DataFrame()
    chk = pl.concat(share_check, how="diagonal_relaxed") if share_check else pl.DataFrame()
    return res, stores if keep else {}, params, chk


WORKERS = max(1, (os.cpu_count() or 2) - 1)


def _season_worker(args):
    s, D, upcoming_only, keep = args
    os.environ.setdefault("SHARE_THREADS", "1")
    return (s,) + _run_serial([s], D, upcoming_only, keep, True)


def run(seasons, D, upcoming_only=False, keep=True, quiet=False, workers=None, resume=False):
    workers = WORKERS if workers is None else workers
    if len(seasons) < 2 or workers < 2:
        return _run_serial(seasons, D, upcoming_only, keep, quiet)
    import concurrent.futures as cf
    import multiprocessing as mp
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    os.environ["SHARE_THREADS"] = "1"
    outs, stores, params, chks = [], {}, {}, []
    t0 = time.time()
    # each finished season is saved to data/share/_parts/, so an interrupted full run (--resume)
    # only redoes the seasons that had not finished
    import pickle
    parts = OUT / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    done = {}
    if resume:
        for s in seasons:
            f = parts / f"{s}.pkl"
            if f.exists():
                with open(f, "rb") as fh:
                    done[s] = pickle.load(fh)
    todo = [s for s in seasons if s not in done]
    results = list(done.values())
    with cf.ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo))), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(_season_worker, (s, D, upcoming_only, keep)) for s in todo]
        for f in cf.as_completed(futs):
            r = f.result()
            with open(parts / f"{r[0]}.pkl", "wb") as fh:
                pickle.dump(r, fh)
            results.append(r)
            if not quiet:
                print(f"  season {r[0]} done  ({time.time() - t0:.0f}s)", flush=True)
    for s, o, st, par, chk in results:
        if True:
            if o.height:
                outs.append(o)
            if chk.height:
                chks.append(chk)
            stores.update(st)
            params.update(par)
    return (pl.concat(outs, how="diagonal_relaxed") if outs else pl.DataFrame(), stores, params,
            pl.concat(chks, how="diagonal_relaxed") if chks else pl.DataFrame())


# ============================================================================ 7. validation
def score(P, y):
    n, K = P.shape
    yc = np.clip(y.astype(int), 0, K - 1)
    F = np.cumsum(P, 1)
    ind = (np.arange(K)[None, :] >= yc[:, None]).astype(float)
    mean = (P * np.arange(K)).sum(1)
    lo = np.where(yc > 0, F[np.arange(n), np.maximum(yc - 1, 0)], 0.0)
    hi = F[np.arange(n), yc]
    pit = lo + np.random.default_rng(0).random(n) * (hi - lo)
    return {"log": float(np.log(np.maximum(P[np.arange(n), yc], 1e-12)).mean()), "rps": float(((F - ind) ** 2).sum(1).mean()),
            "mae": float(np.abs(mean - y).mean()), "bias": float((mean - y).mean()),
            "pit": np.histogram(pit, bins=10, range=(0, 1))[0] / max(n, 1), "cover80": float(((pit > 0.1) & (pit < 0.9)).mean())}


def bb_matrix(T, a, b, K=PMF_MAX + 1):
    k = np.arange(K)[None, :]
    kk = np.minimum(k, T[:, None])
    lp = (gammaln(T[:, None] + 1) - gammaln(kk + 1) - gammaln(T[:, None] - kk + 1)
          + betaln(kk + a[:, None], T[:, None] - kk + b[:, None]) - betaln(a[:, None], b[:, None]))
    p = np.where(k <= T[:, None], np.exp(lp), 0.0)
    return p / p.sum(1, keepdims=True)


def negbin_matrix(mean, r, K=PMF_MAX + 1):
    k = np.arange(K)[None, :]
    m = np.maximum(mean[:, None], 1e-6)
    lp = gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(r / (r + m)) + k * np.log(m / (r + m))
    p = np.exp(lp)
    return p / p.sum(1, keepdims=True)


def clustered(d, g):
    u, gi = np.unique(g, return_inverse=True)
    s = np.bincount(gi, weights=d - d.mean())
    return float(d.mean()), float(np.sqrt((s ** 2).sum()) / len(d))


def table(cands, y, label):
    log(f"   {label}")
    log(f"     {'forecast':46s} {'log score':>9s} {'RPS':>7s} {'MAE':>6s} {'bias':>6s} {'80% cover':>9s}")
    for name, P in cands.items():
        sc = score(P, y)
        log(f"     {name:46s} {sc['log']:9.4f} {sc['rps']:7.4f} {sc['mae']:6.3f} {sc['bias']:+6.2f} {sc['cover80']:9.3f}")


def validate(out, chk, D, tune=(2018, 2021)):
    log("\n== validation (every forecast made with models fitted only on earlier games) ==")
    log(f"   tuning seasons {tune[0]}-{tune[1]}; held-out = everything after")
    pg = D["pg"].filter(pl.col("played")).select("tg", "gsis_id", "targets", "targets_pg_h8")
    # ---- 1. share model alone (given who played and the actual team targets)
    log("\n-- 1. target share alone: who played and the team's actual targets given --")
    for lab, m in (("held-out", pl.col("season") > tune[1]), ("tuning", pl.col("season").is_between(*tune))):
        c = chk.filter(m)
        if c.height == 0:
            continue
        y, T = c["targets"].to_numpy().astype(float), c["T"].to_numpy().astype(float)
        cands = {}
        r = c["tshare_h8_renorm"].to_numpy()
        a0 = 42.0
        cands["Bayesian share, rescaled to active players"] = bb_matrix(T, a0 * r, a0 * (1 - r))
        pg_ = c["pi_glm"].to_numpy(); ag = c["alpha_glm"].to_numpy()
        cands["regression (GLM) only"] = bb_matrix(T, ag * pg_, ag * (1 - pg_))
        pi, a = c["pi"].to_numpy(), c["alpha"].to_numpy()
        cands["PHASE 5 share model"] = bb_matrix(T, a * pi, a * (1 - pi))
        table(cands, y, f"{lab} ({c.height:,} player-games)")
        sc = score(cands["PHASE 5 share model"], y)
        log("     PIT by decile (each ~0.100): " + " ".join(f"{v:.3f}" for v in sc["pit"]))
    # ---- 2. player targets, actives known (adds team volume from Phase 4)
    A = out.filter(pl.col("mode") == "A").join(pg, on=["tg", "gsis_id"], how="inner").join(
        D["tgames"].select("tg", "season"), on="tg")
    log("\n-- 2. player targets with the actives known (share model + Phase 4 team volume) --")
    for lab, m in (("held-out", pl.col("season") > tune[1]), ("tuning", pl.col("season").is_between(*tune))):
        a = A.filter(m)
        if a.height == 0:
            continue
        y = a["targets"].to_numpy().astype(float)
        P = np.array(a["pmf"].to_list(), dtype=float)
        tun = A.filter(pl.col("season").is_between(*tune))
        cands = {}
        if tun.height:
            mt = tun["targets_pg_h8"].fill_null(0).to_numpy()
            r_nb = gs.fit_dispersion(tun["targets"].to_numpy() - mt, mt)
            cands["recent average (8-week), neg. binomial"] = negbin_matrix(a["targets_pg_h8"].fill_null(0).to_numpy(), r_nb)
        cands["PHASE 5 (simulated)"] = P
        table(cands, y, f"{lab} ({a.height:,} player-games)")
        sc = score(P, y)
        log("     PIT by decile (each ~0.100): " + " ".join(f"{v:.3f}" for v in sc["pit"]))
        if lab == "held-out":
            mean = (P * np.arange(P.shape[1])).sum(1)
            d = a.select("position").with_columns(pl.Series("mean", mean), pl.Series("y", y),
                                                  pl.Series("var", (P * np.arange(P.shape[1]) ** 2).sum(1) - mean ** 2))
            log("     by predicted targets:  predicted / actual / spread ratio (actual var / forecast var)")
            for lo_, hi_ in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 99)):
                x = d.filter((pl.col("mean") >= lo_) & (pl.col("mean") < hi_))
                if x.height:
                    log(f"       [{lo_},{hi_:>2}) n={x.height:6,d}  {x['mean'].mean():5.2f} / {x['y'].mean():5.2f} / "
                        f"{((x['y'] - x['mean']) ** 2).mean() / x['var'].mean():.3f}")
            for pos in POSITIONS:
                x = d.filter(pl.col("position") == pos)
                log(f"       {pos}: n={x.height:6,d}  {x['mean'].mean():5.2f} / {x['y'].mean():5.2f} / "
                    f"{((x['y'] - x['mean']) ** 2).mean() / x['var'].mean():.3f}")
    # ---- 3. before inactives (the weekly run)
    B = out.filter(pl.col("mode") == "B").join(D["tgames"].select("tg", "season"), on="tg").join(
        pg.select("tg", "gsis_id", "targets"), on=["tg", "gsis_id"], how="left").with_columns(
        pl.col("targets").fill_null(0), pl.col("targets").is_not_null().alias("appeared_any"))
    app = D["pg"].filter(pl.col("played")).select("tg", "gsis_id", pl.lit(True).alias("appeared"))
    B = B.join(app, on=["tg", "gsis_id"], how="left").with_columns(pl.col("appeared").fill_null(False))
    log("\n-- 3. before inactives (who plays uncertain - what the weekly run gives) --")
    hb = B.filter(pl.col("season") > tune[1])
    if hb.height:
        y = hb["targets"].to_numpy().astype(float)
        table({"PHASE 5, before inactives": np.array(hb["pmf"].to_list(), dtype=float)}, y,
              f"held-out ({hb.height:,} rostered player-games)")
        pa, ap = hb["p_avail"].to_numpy(), hb["appeared"].cast(pl.Float64).to_numpy()
        ll = -(ap * np.log(np.clip(pa, 1e-6, 1)) + (1 - ap) * np.log(np.clip(1 - pa, 1e-6, 1))).mean()
        log(f"     availability: log loss {ll:.4f}, Brier {((pa - ap) ** 2).mean():.4f}")
        cal = hb.join(D["cand"].select("tg", "gsis_id", "rs"), on=["tg", "gsis_id"], how="left")
        for st in ("None", "Questionable", "Doubtful", "Out"):
            x = cal.filter(pl.col("rs") == st)
            if x.height:
                log(f"       report {st:12s} n={x.height:6,d}  predicted plays {x['p_avail'].mean():.3f}  actual {x['appeared'].cast(pl.Float64).mean():.3f}")
        bins = [0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.01]
        for lo_, hi_ in zip(bins[:-1], bins[1:]):
            x = hb.filter((pl.col("p_avail") >= lo_) & (pl.col("p_avail") < hi_))
            if x.height:
                log(f"       predicted {lo_:.2f}-{min(hi_, 1):.2f}: n={x.height:6,d}  predicted {x['p_avail'].mean():.3f}  actual {x['appeared'].cast(pl.Float64).mean():.3f}")
    done = D["pg"].filter(pl.col("played") & (pl.col("season") > tune[1])).join(hb.select("tg").unique(), on="tg")
    miss = done.join(B.select("tg", "gsis_id"), on=["tg", "gsis_id"], how="anti")
    tot = done["targets"].sum()
    log(f"     targets to players not on the pregame roster (practice-squad call-ups, late signings): "
        f"{miss['targets'].sum() / max(tot, 1):.2%} - the before-inactives forecast cannot see them")


# ============================================================================ 8. tests and main
def leakage_test(season, week):
    """Predict one week twice: with all data, and with every outcome from that week on deleted
    (and later games dropped). Same seeds, so any difference = information from the future."""
    log(f"\n== leakage test: {season} week {week} ==")
    games = pl.read_parquet(FEAT / "games.parquet")
    wk = games.filter((pl.col("season") == season) & (pl.col("week") == week))
    cutoff, through = wk["gameday"].min(), wk["gameday"].max()
    a, _, _, _ = _run_serial([season], prepare(), keep=False, quiet=True, only_week=week)
    b, _, _, _ = _run_serial([season], prepare(cutoff, through), keep=False, quiet=True, only_week=week)
    a, b = a.sort("mode", "tg", "gsis_id"), b.sort("mode", "tg", "gsis_id")
    ok = a.height == b.height and a.height > 0
    diff = max(float((a[c] - b[c]).abs().max()) for c in ("mean", "sd", "p_appear", "mean_if_plays")) if ok else float("inf")
    ok = ok and diff < 1e-9
    log(f"  {a.height} player rows, max difference = {diff:.2e}  ->  {'PASSED' if ok else 'FAILED'}")
    return ok


def equivalence_test(season, week):
    """The weekly run reproduces the backtest: the full chain of weekly fits up to `week` versus
    one fit on that day's data. Every fit starts from the same point, so they must agree."""
    log(f"\n== equivalence test (weekly run vs backtest): {season} week {week} ==")
    games = pl.read_parquet(FEAT / "games.parquet")
    wk = games.filter((pl.col("season") == season) & (pl.col("week") == week))
    a, _, _, _ = _run_serial([season], prepare(), keep=False, quiet=True, upto_week=week)
    a = a.join(prepare()["tgames"].filter(pl.col("week") == week).select("tg"), on="tg").sort("mode", "tg", "gsis_id")
    b, _, _, _ = _run_serial([season], prepare(wk["gameday"].min(), wk["gameday"].max()), keep=False, quiet=True, only_week=week)
    b = b.sort("mode", "tg", "gsis_id")
    ok = a.height == b.height and a.height > 0
    diff = max(float((a[c] - b[c]).abs().max()) for c in ("mean", "sd", "p_appear")) if ok else float("inf")
    ok = ok and diff < 1e-6
    log(f"  {a.height} player rows, max difference = {diff:.2e}  ->  {'PASSED' if ok else 'FAILED'}")
    return ok


def save(out, stores, prefix, D):
    OUT.mkdir(parents=True, exist_ok=True)
    info = pl.concat([D["cand"].select("tg", "gsis_id", "player_name", "position", "team", "game_id", "season", "week"),
                      D["pg"].select("tg", "gsis_id", "player_name", "position", "team", "game_id", "season", "week")],
                     how="diagonal_relaxed").unique(["tg", "gsis_id"], keep="first")
    res = out.join(info, on=["tg", "gsis_id"], how="left").join(D["cand"].select("tg", "gsis_id", "rs"),
                                                              on=["tg", "gsis_id"], how="left")
    for s, st in stores.items():
        keys, ids, tgt, plays = [], [], [], []
        for k, v in st.items():
            for i, g in enumerate(v["ids"]):
                keys.append(k); ids.append(g); tgt.append(v["targets"][i]); plays.append(v["plays"][i])
        if keys:
            np.savez_compressed(OUT / f"{prefix}{s}.npz", key=np.array(keys), gsis_id=np.array(ids),
                                targets=np.stack(tgt).astype(np.int8), plays=np.stack(plays).astype(bool))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upcoming", action="store_true", help="only the upcoming games (weekly use)")
    ap.add_argument("--leakage-test", type=str, default=None, metavar="SEASON-WEEK")
    ap.add_argument("--equivalence-test", type=str, default=None, metavar="SEASON-WEEK")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--resume", action="store_true", help="full run: keep seasons already finished by an interrupted run")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for flag, fn, name in ((args.leakage_test, leakage_test, "leakage_test.txt"),
                           (args.equivalence_test, equivalence_test, "equivalence_test.txt")):
        if flag:
            s_, w_ = (int(x) for x in flag.split("-"))
            ok = fn(s_, w_)
            (OUT / name).write_text("\n".join(LOG), encoding="utf-8")
            raise SystemExit(0 if ok else 1)
    t0 = time.time()
    D = prepare()
    last = int(D["games"]["season"].max())
    if args.upcoming:
        log("== target share for upcoming games ==")
        out, stores, params, _ = _run_serial([last], D, upcoming_only=True)
        res = save(out, stores, "share_sims_upcoming_", D)
        path = OUT / "player_targets.parquet"
        if path.exists():
            old = pl.read_parquet(path)
            res = pl.concat([old.join(res.select("tg").unique(), on="tg", how="anti"), res], how="diagonal_relaxed")
        res.write_parquet(path, compression="zstd")
        up = res.filter(pl.col("mode") == "B").join(D["tgames"].filter(~pl.col("played")).select("tg"), on="tg")
        with pl.Config(tbl_rows=-1, tbl_width_chars=160, fmt_str_lengths=24):
            log(str(up.filter(pl.col("mean") >= 2.0).sort("tg", "mean", descending=[False, True]).select(
                "game_id", "team", "player_name", "position", "rs", pl.col("p_appear").round(2),
                pl.col("mean").round(2), pl.col("sd").round(2), pl.col("mean_if_plays").round(2))))
        log(f"  ({time.time() - t0:.0f}s)")
        (OUT / "upcoming_report.txt").write_text("\n".join(LOG), encoding="utf-8")
        return
    seasons = list(range(FIRST_SEASON + 1, last + 1))
    log(f"== target share, seasons {seasons[0]}-{seasons[-1]} ==")
    out, stores, params, chk = run(seasons, D, workers=args.workers, resume=args.resume)
    res = save(out, stores, "share_sims_", D)
    res.write_parquet(OUT / "player_targets.parquet", compression="zstd")
    chk.write_parquet(OUT / "share_check.parquet", compression="zstd")
    (OUT / "share_params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")
    import shutil
    shutil.rmtree(OUT / "_parts", ignore_errors=True)
    log(f"  {res.height:,} player-game forecasts  ({time.time() - t0:.0f}s)")
    lastk = max(k for k in params if "-" in k)
    p = params[lastk]
    log(f"\n-- latest share model ({lastk}): Dirichlet concentration {p['glm_alpha']:.1f}, {p['n_train_rows']:,} training rows --")
    for k, v in p["glm_beta_per_unit"].items():
        log(f"   {k:20s} {v:+.3f}")
    sp = params[str(last)]
    c = sp["alpha_function"]
    log(f"   dispersion by share (alpha; higher = steadier): " + ", ".join(
        f"{q:.0%} share -> {alpha_of(np.array([q]), np.zeros(1), np.zeros(1), c)[0]:.0f}" for q in (0.03, 0.08, 0.15, 0.25)))
    validate(res, chk, D)
    (OUT / "validation_report.txt").write_text("\n".join(LOG), encoding="utf-8")


if __name__ == "__main__":
    main()
