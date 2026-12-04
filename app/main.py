
import os
import sys
import json
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — fixes blank charts in Streamlit
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st
from dotenv import load_dotenv

# Ensure root path is importable when launched via streamlit run app/main.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.analytics.tactical_engine import TacticalAnalyzerEngine
from app.ai.insight_generator import TacticalAIInsightGenerator
from app.auth import (
    bootstrap_default_users,
    authenticate,
    register_user,
    change_password,
    delete_user,
    list_users,
    get_all_users_with_passwords,
    VALID_ROLES,
    ROLE_LABELS,
    ROLE_PERMISSIONS,
    can,
)
from app.activity_log import (
    log_event,
    read_logs,
    clear_logs,
    LOGIN, LOGOUT, REGISTER, FILE_UPLOAD, DOWNLOAD,
    ANALYSIS_RUN, PASSWORD_CHANGE, USER_DELETE, FAILED_LOGIN, USER_REGISTER,
)
from app.anomaly_detector import (
    detect_player_anomalies,
    detect_event_anomalies,
    detect_tracking_anomalies,
    detect_match_stat_anomalies,
)

load_dotenv()
bootstrap_default_users()   # seed admin + analyst accounts on first run

st.set_page_config(
    page_title="AI Football Tactical Performance Analyzer",
    page_icon="⚽",
    layout="wide",
)

# ── Template data for download ────────────────────────────────────────────────
EVENTS_TEMPLATE = {
    "match_info": {
        "match_id": "YOUR-MATCH-ID",
        "home_team": "Home Team",
        "away_team": "Away Team",
        "formation_home": "4-3-3",
        "formation_away": "4-4-2",
        "pitch_length": 105,
        "pitch_width": 68
    },
    "events": [
        {"event_id": 1, "minute": 1, "team": "Home Team", "player": "GK1",  "recipient": "CB4",  "type": "Pass", "outcome": "Complete",   "x": 8,  "y": 34, "end_x": 22, "end_y": 20},
        {"event_id": 2, "minute": 2, "team": "Home Team", "player": "CB4",  "recipient": "CM8",  "type": "Pass", "outcome": "Complete",   "x": 22, "y": 20, "end_x": 50, "end_y": 28},
        {"event_id": 3, "minute": 3, "team": "Home Team", "player": "CM8",  "recipient": "LW11", "type": "Pass", "outcome": "Incomplete", "x": 50, "y": 28, "end_x": 72, "end_y": 10},
        {"event_id": 4, "minute": 4, "team": "Home Team", "player": "LW11", "recipient": "ST9",  "type": "Pass", "outcome": "Complete",   "x": 72, "y": 10, "end_x": 88, "end_y": 30},
        {"event_id": 5, "minute": 4, "team": "Home Team", "player": "ST9",  "recipient": None,   "type": "Shot", "outcome": "Goal",       "x": 88, "y": 30, "end_x": 105,"end_y": 34}
    ]
}

TRACKING_TEMPLATE_ROWS = (
    "frame,minute,player,role,x,y,speed_mps\n"
    "100,1,GK1,GK,8.0,34.0,1.1\n"
    "100,1,CB4,DEF,22.0,20.0,2.8\n"
    "100,1,CB5,DEF,24.0,48.0,2.6\n"
    "100,1,LB3,DEF,38.0,10.0,4.2\n"
    "100,1,RB2,DEF,40.0,58.0,3.9\n"
    "100,1,CM8,MID,52.0,28.0,5.2\n"
    "100,1,LW11,FWD,72.0,10.0,6.4\n"
    "100,1,RW7,FWD,70.0,58.0,5.8\n"
    "100,1,ST9,FWD,86.0,32.0,6.1\n"
    "200,45,GK1,GK,9.0,34.0,0.9\n"
    "200,45,CB4,DEF,24.0,21.0,2.9\n"
    "200,45,CB5,DEF,25.0,47.0,2.7\n"
    "200,45,LB3,DEF,40.0,10.0,4.5\n"
    "200,45,RB2,DEF,42.0,58.0,4.0\n"
    "200,45,CM8,MID,54.0,27.0,5.4\n"
    "200,45,LW11,FWD,74.0,11.0,6.6\n"
    "200,45,RW7,FWD,72.0,59.0,5.9\n"
    "200,45,ST9,FWD,88.0,32.0,6.3\n"
)

# ── Required columns ──────────────────────────────────────────────────────────
REQUIRED_EVENT_COLS = {"event_id", "minute", "player", "type", "outcome", "x", "y", "end_x", "end_y"}
REQUIRED_TRACKING_COLS = {"frame", "minute", "player", "role", "x", "y", "speed_mps"}


def validate_events(df: pd.DataFrame):
    missing = REQUIRED_EVENT_COLS - set(df.columns)
    if missing:
        st.error(f"❌ Match Events file is missing required columns: **{', '.join(sorted(missing))}**\n\nDownload the template below to see the correct format.")
        st.stop()
    if "type" in df.columns:
        unknown_types = set(df["type"].dropna().unique()) - {"Pass", "Shot"}
        if unknown_types:
            st.warning(f"⚠️ Unknown event types found: {unknown_types}. Only 'Pass' and 'Shot' are analysed.")


def validate_tracking(df: pd.DataFrame):
    missing = REQUIRED_TRACKING_COLS - set(df.columns)
    if missing:
        st.error(f"❌ Player Tracking file is missing required columns: **{', '.join(sorted(missing))}**\n\nDownload the template below to see the correct format.")
        st.stop()
    if "role" in df.columns:
        unknown_roles = set(df["role"].dropna().unique()) - {"GK", "DEF", "MID", "FWD"}
        if unknown_roles:
            st.warning(f"⚠️ Unknown roles found: {unknown_roles}. Expected GK / DEF / MID / FWD.")


def draw_pitch_network(
    avg_positions: dict,
    pass_links: list,
    tracking_df: pd.DataFrame,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_facecolor("#1b4d2e")

    pitch = patches.Rectangle((0, 0), pitch_length, pitch_width, linewidth=2, edgecolor="white", facecolor="none")
    ax.add_patch(pitch)
    ax.plot([pitch_length / 2, pitch_length / 2], [0, pitch_width], color="white", linewidth=1.5)
    center_circle = patches.Circle((pitch_length / 2, pitch_width / 2), 9.15, linewidth=1.5, edgecolor="white", facecolor="none")
    ax.add_patch(center_circle)
    ax.add_patch(patches.Rectangle((0, (pitch_width - 40.3) / 2), 16.5, 40.3, linewidth=1.5, edgecolor="white", facecolor="none"))
    ax.add_patch(patches.Rectangle((pitch_length - 16.5, (pitch_width - 40.3) / 2), 16.5, 40.3, linewidth=1.5, edgecolor="white", facecolor="none"))

    if not tracking_df.empty:
        ax.scatter(tracking_df["x"], tracking_df["y"], c="#ffd166", alpha=0.28, s=90, label="Tracking Positions")

    for link in pass_links:
        p1, p2, cnt = link["player"], link["recipient"], link["count"]
        if p1 in avg_positions and p2 in avg_positions:
            x1, y1 = avg_positions[p1]["x"], avg_positions[p1]["y"]
            x2, y2 = avg_positions[p2]["x"], avg_positions[p2]["y"]
            ax.plot([x1, x2], [y1, y2], color="#00f5d4", linewidth=1.2 + cnt * 0.9, alpha=0.75)

    for player, coords in avg_positions.items():
        ax.scatter(coords["x"], coords["y"], s=320, color="#ef476f", edgecolors="white", linewidth=1.5, zorder=5)
        ax.text(coords["x"], coords["y"] + 1.8, player, color="white", fontsize=8.5, fontweight="bold", ha="center", zorder=6)

    ax.set_xlim(-2, pitch_length + 2)
    ax.set_ylim(-2, pitch_width + 2)
    ax.set_title("Tactical Passing Network & Player Movement Footprint", color="#111827", fontsize=12, fontweight="bold")
    ax.set_xlabel("Attacking Direction → (meters)")
    ax.set_ylabel("Pitch Width (meters)")
    plt.tight_layout()
    return fig


def draw_shot_map(events_df: pd.DataFrame, pitch_length: float = 105.0, pitch_width: float = 68.0):
    shots = events_df[events_df["type"] == "Shot"].copy()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.set_facecolor("#1b4d2e")

    # Draw attacking half only
    ax.set_xlim(pitch_length / 2, pitch_length + 2)
    ax.set_ylim(-2, pitch_width + 2)
    ax.add_patch(patches.Rectangle((pitch_length / 2, 0), pitch_length / 2, pitch_width, linewidth=2, edgecolor="white", facecolor="none"))
    ax.add_patch(patches.Rectangle((pitch_length - 16.5, (pitch_width - 40.3) / 2), 16.5, 40.3, linewidth=1.5, edgecolor="white", facecolor="none"))
    ax.add_patch(patches.Rectangle((pitch_length - 5.5, (pitch_width - 18.3) / 2), 5.5, 18.3, linewidth=1.2, edgecolor="white", facecolor="none"))

    color_map = {"Goal": "#06d6a0", "On Target": "#ffd166", "Saved": "#ffd166", "Off Target": "#ef476f", "Blocked": "#ef476f"}
    marker_map = {"Goal": "*", "On Target": "o", "Saved": "o", "Off Target": "x", "Blocked": "x"}

    for _, row in shots.iterrows():
        outcome = row.get("outcome", "Off Target")
        color = color_map.get(outcome, "#aaaaaa")
        marker = marker_map.get(outcome, "o")
        size = 300 if outcome == "Goal" else 160
        ax.scatter(row["x"], row["y"], c=color, marker=marker, s=size, edgecolors="white", linewidth=0.8, zorder=5)
        player_label = str(row.get("player", ""))
        ax.text(row["x"], row["y"] + 1.5, player_label, color="white", fontsize=7, ha="center", zorder=6)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#06d6a0", markersize=12, label="Goal"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffd166", markersize=10, label="On Target / Saved"),
        Line2D([0], [0], marker="x", color="#ef476f", markersize=10, label="Off Target / Blocked"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8, framealpha=0.4, labelcolor="white", facecolor="#1b4d2e")
    ax.set_title("Shot Map (Attacking Half)", color="#111827", fontsize=11, fontweight="bold")
    ax.set_xlabel("Attacking Direction →")
    ax.set_ylabel("Pitch Width (meters)")
    plt.tight_layout()
    return fig


def draw_pass_timeline(events_df: pd.DataFrame):
    passes = events_df[events_df["type"] == "Pass"].copy()
    if passes.empty:
        return None
    passes["minute_bin"] = (passes["minute"] // 5) * 5
    grouped = passes.groupby(["minute_bin", "outcome"]).size().unstack(fill_value=0).reset_index()
    if "Complete" not in grouped.columns:
        grouped["Complete"] = 0
    if "Incomplete" not in grouped.columns:
        grouped["Incomplete"] = 0

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(grouped["minute_bin"], grouped["Complete"],   width=4, color="#06d6a0", label="Complete",   align="edge")
    ax.bar(grouped["minute_bin"], grouped["Incomplete"], width=4, color="#ef476f", label="Incomplete", align="edge",
           bottom=grouped["Complete"])
    ax.set_xlabel("Match Minute")
    ax.set_ylabel("Passes")
    ax.set_title("Pass Volume by 5-Minute Interval", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xticks(range(0, int(passes["minute"].max()) + 10, 5))
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


def build_player_stats(events_df: pd.DataFrame, tracking_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-player stats from events and tracking data."""
    players = sorted(events_df["player"].dropna().unique().tolist())
    rows = []
    for p in players:
        p_events = events_df[events_df["player"] == p]
        p_passes = p_events[p_events["type"] == "Pass"]
        p_shots  = p_events[p_events["type"] == "Shot"]

        total_passes     = len(p_passes)
        completed_passes = int((p_passes["outcome"] == "Complete").sum())
        pass_acc         = round(completed_passes / total_passes * 100, 1) if total_passes else 0.0

        # Progressive passes (dx >= 10m)
        prog = 0
        if total_passes:
            dx = p_passes["end_x"] - p_passes["x"]
            prog = int((dx >= 10.0).sum())

        # Assists = completed passes whose recipient scored next event (simple: recipient in same minute has a Goal Shot)
        assists = 0
        if "recipient" in p_passes.columns:
            for _, row in p_passes[p_passes["outcome"] == "Complete"].iterrows():
                recip = row.get("recipient")
                minute = row.get("minute")
                if pd.notna(recip):
                    next_goal = events_df[
                        (events_df["player"] == recip) &
                        (events_df["type"] == "Shot") &
                        (events_df["outcome"] == "Goal") &
                        (events_df["minute"] >= minute) &
                        (events_df["minute"] <= minute + 2)
                    ]
                    if not next_goal.empty:
                        assists += 1

        total_shots    = len(p_shots)
        goals          = int((p_shots["outcome"] == "Goal").sum())
        shots_on_tgt   = int(p_shots["outcome"].isin(["Goal", "On Target", "Saved"]).sum())
        shot_conv      = round(goals / total_shots * 100, 1) if total_shots else 0.0

        # Tracking stats
        avg_speed = peak_speed = distance_covered = 0.0
        if not tracking_df.empty and "player" in tracking_df.columns:
            p_track = tracking_df[tracking_df["player"] == p]
            if not p_track.empty:
                avg_speed  = round(float(p_track["speed_mps"].mean()), 2)
                peak_speed = round(float(p_track["speed_mps"].max()), 2)
                # Approx distance: speed * 5 seconds per frame (sample rate assumption)
                distance_covered = round(float(p_track["speed_mps"].sum() * 5 / 1000), 2)  # km

        rows.append({
            "Player":               p,
            "Total Passes":         total_passes,
            "Completed Passes":     completed_passes,
            "Pass Accuracy (%)":    pass_acc,
            "Progressive Passes":   prog,
            "Assists":              assists,
            "Total Shots":          total_shots,
            "Shots on Target":      shots_on_tgt,
            "Goals":                goals,
            "Shot Conv (%)":        shot_conv,
            "Avg Speed (m/s)":      avg_speed,
            "Peak Speed (m/s)":     peak_speed,
            "Est. Distance (km)":   distance_covered,
        })
    return pd.DataFrame(rows)


def draw_radar_comparison(stats_df: pd.DataFrame, p1: str, p2: str):
    """Draw a radar chart comparing two players across 6 key metrics."""
    metrics = [
        "Pass Accuracy (%)",
        "Progressive Passes",
        "Assists",
        "Goals",
        "Shots on Target",
        "Avg Speed (m/s)",
    ]
    # Normalize each metric to 0-100 scale relative to max across all players
    norm_df = stats_df.copy().set_index("Player")
    for m in metrics:
        col_max = norm_df[m].max()
        norm_df[m] = (norm_df[m] / col_max * 100) if col_max > 0 else 0.0

    vals_p1 = [float(norm_df.loc[p1, m]) if p1 in norm_df.index else 0 for m in metrics]
    vals_p2 = [float(norm_df.loc[p2, m]) if p2 in norm_df.index else 0 for m in metrics]

    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    vals_p1 += vals_p1[:1]
    vals_p2 += vals_p2[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    ax.set_facecolor("#f7f9fb")
    ax.plot(angles, vals_p1, color="#ef476f", linewidth=2, label=p1)
    ax.fill(angles, vals_p1, color="#ef476f", alpha=0.25)
    ax.plot(angles, vals_p2, color="#3b82d4", linewidth=2, label=p2)
    ax.fill(angles, vals_p2, color="#3b82d4", alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=6, color="grey")
    ax.set_title("Player Radar Comparison\n(normalized to squad max)", fontsize=10, fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    plt.tight_layout()
    return fig


def draw_comparison_bars(stats_df: pd.DataFrame, p1: str, p2: str):
    """Side-by-side bar chart for key counting stats."""
    metrics = ["Total Passes", "Completed Passes", "Progressive Passes",
               "Assists", "Total Shots", "Goals"]

    p1_row = stats_df[stats_df["Player"] == p1].iloc[0] if p1 in stats_df["Player"].values else None
    p2_row = stats_df[stats_df["Player"] == p2].iloc[0] if p2 in stats_df["Player"].values else None
    if p1_row is None or p2_row is None:
        return None

    v1 = [float(p1_row[m]) for m in metrics]
    v2 = [float(p2_row[m]) for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - width / 2, v1, width, label=p1, color="#ef476f", edgecolor="white")
    ax.bar(x + width / 2, v2, width, label=p2, color="#3b82d4", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("Head-to-Head Stat Comparison", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def build_export_report(match_info, results, events_df):
    passing  = results["passing_metrics"]
    movement = results["movement_metrics"]
    shooting = results["shooting_metrics"]
    profile  = results["tactical_profile"]

    summary_rows = [
        {"Section": "Match", "Metric": "Home Team",           "Value": match_info.get("home_team", "")},
        {"Section": "Match", "Metric": "Away Team",           "Value": match_info.get("away_team", "")},
        {"Section": "Match", "Metric": "Formation (Home)",    "Value": match_info.get("formation_home", "")},
        {"Section": "Passing", "Metric": "Total Passes",       "Value": passing["total_passes"]},
        {"Section": "Passing", "Metric": "Completed Passes",   "Value": passing["completed_passes"]},
        {"Section": "Passing", "Metric": "Pass Accuracy (%)",  "Value": passing["pass_accuracy_pct"]},
        {"Section": "Passing", "Metric": "Progressive Passes", "Value": passing["progressive_passes"]},
        {"Section": "Passing", "Metric": "Left Flank Share (%)",    "Value": passing["flank_distribution_pct"]["Left"]},
        {"Section": "Passing", "Metric": "Central Flank Share (%)", "Value": passing["flank_distribution_pct"]["Central"]},
        {"Section": "Passing", "Metric": "Right Flank Share (%)",   "Value": passing["flank_distribution_pct"]["Right"]},
        {"Section": "Passing", "Metric": "Left Flank Accuracy (%)",    "Value": passing["flank_accuracy_pct"].get("Left", 0)},
        {"Section": "Passing", "Metric": "Central Flank Accuracy (%)", "Value": passing["flank_accuracy_pct"].get("Central", 0)},
        {"Section": "Passing", "Metric": "Right Flank Accuracy (%)",   "Value": passing["flank_accuracy_pct"].get("Right", 0)},
        {"Section": "Shooting", "Metric": "Total Shots",         "Value": shooting["total_shots"]},
        {"Section": "Shooting", "Metric": "Shots on Target",     "Value": shooting["shots_on_target"]},
        {"Section": "Shooting", "Metric": "Goals",               "Value": shooting["goals"]},
        {"Section": "Shooting", "Metric": "Shot Conversion (%)", "Value": shooting["shot_conversion_pct"]},
        {"Section": "Movement", "Metric": "Avg Team Speed (m/s)",       "Value": movement["avg_team_speed_mps"]},
        {"Section": "Movement", "Metric": "Team Compactness (m)",       "Value": movement["team_compactness_m"]},
        {"Section": "Movement", "Metric": "Defensive Line Height (m)",  "Value": movement["defensive_line_height_m"]},
    ]
    for s in profile["strengths"]:
        summary_rows.append({"Section": "Strength",       "Metric": s, "Value": ""})
    for w in profile["weaknesses"]:
        summary_rows.append({"Section": "Weakness",       "Metric": w, "Value": ""})
    for r in profile["recommendations"]:
        summary_rows.append({"Section": "Recommendation", "Metric": r, "Value": ""})

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)
        events_df.to_excel(writer, sheet_name="Raw Events", index=False)
        pd.DataFrame(passing["top_pass_links"]).to_excel(writer, sheet_name="Pass Links", index=False)
        pd.DataFrame(movement["player_movement_summary"]).to_excel(writer, sheet_name="Player Movement", index=False)
    buf.seek(0)
    return buf


# ── Login / Register UI ───────────────────────────────────────────────────────
def show_login_page():
    """Full-page login & registration screen shown before the app loads."""
    st.markdown(
        """
        <style>
        .login-wrap {
            max-width: 480px;
            margin: 0 auto;
        }
        .login-banner {
            width: 100%;
            border-radius: 12px 12px 0 0;
            overflow: hidden;
            display: block;
        }
        .login-box {
            max-width: 480px;
            margin: 0 auto;
            padding: 1.8rem 2.5rem 2rem 2.5rem;
            background: #f7f8fa;
            border: 1px solid #e5e7eb;
            border-top: none;
            border-radius: 0 0 12px 12px;
        }
        .login-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #1f2328;
            margin: 0 0 0.2rem 0;
        }
        .login-sub {
            font-size: 0.9rem;
            color: #57606a;
            margin-bottom: 1.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── Football pitch banner (pure SVG, no external URLs) ────────────────────
    st.markdown(
        """
        <div class="login-wrap">
        <svg class="login-banner" viewBox="0 0 480 160" xmlns="http://www.w3.org/2000/svg">
          <!-- Pitch background -->
          <rect width="480" height="160" fill="#1b4d2e"/>
          <!-- Alternating stripe bands -->
          <rect x="0"   y="0" width="48" height="160" fill="#1e5231" opacity="0.6"/>
          <rect x="96"  y="0" width="48" height="160" fill="#1e5231" opacity="0.6"/>
          <rect x="192" y="0" width="48" height="160" fill="#1e5231" opacity="0.6"/>
          <rect x="288" y="0" width="48" height="160" fill="#1e5231" opacity="0.6"/>
          <rect x="384" y="0" width="48" height="160" fill="#1e5231" opacity="0.6"/>
          <!-- Pitch outline -->
          <rect x="12" y="10" width="456" height="140" fill="none" stroke="white" stroke-width="2"/>
          <!-- Halfway line -->
          <line x1="240" y1="10" x2="240" y2="150" stroke="white" stroke-width="1.5"/>
          <!-- Centre circle -->
          <circle cx="240" cy="80" r="28" fill="none" stroke="white" stroke-width="1.5"/>
          <circle cx="240" cy="80" r="2" fill="white"/>
          <!-- Left penalty area -->
          <rect x="12" y="40" width="60" height="80" fill="none" stroke="white" stroke-width="1.5"/>
          <!-- Left 6-yard box -->
          <rect x="12" y="58" width="22" height="44" fill="none" stroke="white" stroke-width="1.5"/>
          <!-- Left goal -->
          <rect x="4" y="66" width="8" height="28" fill="none" stroke="white" stroke-width="2"/>
          <!-- Right penalty area -->
          <rect x="408" y="40" width="60" height="80" fill="none" stroke="white" stroke-width="1.5"/>
          <!-- Right 6-yard box -->
          <rect x="446" y="58" width="22" height="44" fill="none" stroke="white" stroke-width="1.5"/>
          <!-- Right goal -->
          <rect x="468" y="66" width="8" height="28" fill="none" stroke="white" stroke-width="2"/>
          <!-- Left corner arcs -->
          <path d="M12 10 Q22 10 22 22" fill="none" stroke="white" stroke-width="1.2"/>
          <path d="M12 150 Q22 150 22 138" fill="none" stroke="white" stroke-width="1.2"/>
          <!-- Right corner arcs -->
          <path d="M468 10 Q458 10 458 22" fill="none" stroke="white" stroke-width="1.2"/>
          <path d="M468 150 Q458 150 458 138" fill="none" stroke="white" stroke-width="1.2"/>
          <!-- Penalty spots -->
          <circle cx="68"  cy="80" r="2" fill="white"/>
          <circle cx="412" cy="80" r="2" fill="white"/>
          <!-- Title text -->
          <text x="240" y="68" text-anchor="middle" font-family="'Segoe UI',Arial,sans-serif"
                font-size="22" font-weight="bold" fill="white" letter-spacing="1">
            ⚽ Football Tactical Analyzer
          </text>
          <text x="240" y="92" text-anchor="middle" font-family="'Segoe UI',Arial,sans-serif"
                font-size="11" fill="#c8f5d4" letter-spacing="0.5">
            AI-Powered Performance Intelligence Platform
          </text>
          <!-- Role badges -->
          <rect x="130" y="108" width="52" height="18" rx="9" fill="#06d6a0" opacity="0.85"/>
          <text x="156" y="120" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" fill="#1b4d2e" font-weight="bold">🛡️ ADMIN</text>
          <rect x="190" y="108" width="52" height="18" rx="9" fill="#ffd166" opacity="0.85"/>
          <text x="216" y="120" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" fill="#1b4d2e" font-weight="bold">🏆 COACH</text>
          <rect x="250" y="108" width="58" height="18" rx="9" fill="#3b82d4" opacity="0.85"/>
          <text x="279" y="120" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" fill="white" font-weight="bold">📊 ANALYST</text>
          <rect x="316" y="108" width="48" height="18" rx="9" fill="#ef476f" opacity="0.85"/>
          <text x="340" y="120" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" fill="white" font-weight="bold">🔍 SCOUT</text>
        </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="login-box">', unsafe_allow_html=True)
    st.markdown('<p class="login-title">Welcome back</p>', unsafe_allow_html=True)
    st.markdown('<p class="login-sub">Sign in to access your tactical dashboard</p>', unsafe_allow_html=True)

    auth_tab, reg_tab = st.tabs(["🔑 Login", "📝 Register"])

    with auth_tab:
        with st.form("login_form"):
            uname = st.text_input("Player Name")
            pwd   = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log In", use_container_width=True)
        if submitted:
            user = authenticate(uname, pwd)
            if user:
                st.session_state["user"] = user
                log_event(user["username"], user["role"], LOGIN,
                          {"method": "password"})
                st.rerun()
            else:
                log_event(uname.strip().lower() or "unknown", "unknown",
                          FAILED_LOGIN, {"attempted_username": uname})
                st.error("❌ Invalid player name or password.")

    with reg_tab:
        st.markdown("Create a new **analyst** account. Other roles can only be assigned by an admin.")
        with st.form("register_form"):
            reg_uname  = st.text_input("Choose a Player Name")
            reg_pwd    = st.text_input("Choose a Password (min 6 chars)", type="password")
            reg_pwd2   = st.text_input("Confirm Password", type="password")
            reg_submit = st.form_submit_button("Create Account", use_container_width=True)
        if reg_submit:
            if not reg_uname.strip():
                st.error("❌ Player name cannot be empty.")
            elif len(reg_pwd) < 6:
                st.error("❌ Password must be at least 6 characters.")
            elif reg_pwd != reg_pwd2:
                st.error("❌ Passwords do not match.")
            else:
                ok, msg = register_user(reg_uname.strip(), reg_pwd, role="analyst")
                if ok:
                    log_event(reg_uname.strip().lower(), "analyst", REGISTER,
                              {"registered_by": "self"})
                    st.success(f"✅ Account created! You can now log in as **{reg_uname.strip()}**.")
                else:
                    st.error(f"❌ {msg}")

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div style='text-align:center;margin-top:2rem;font-size:12px;color:#57606a;'>
            <b>Default Players</b> — admin / <code>Admin@123</code> &nbsp;|&nbsp;
            coach1 / <code>Coach@123</code> &nbsp;|&nbsp;
            analyst1 / <code>Analyst@123</code> &nbsp;|&nbsp;
            scout1 / <code>Scout@123</code> &nbsp;|&nbsp;
            moderator1 / <code>Moderator@123</code> &nbsp;|&nbsp;
            viewer1 / <code>Viewer@123</code>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_admin_panel():
    """Admin-only player management section shown in the sidebar."""
    with st.sidebar.expander("🛡️ Admin Panel — Player Management", expanded=False):
        st.markdown("#### ➕ Create New Player Account")
        with st.form("reg_form"):
            new_uname = st.text_input("Player Name")
            new_pwd   = st.text_input("Password (min 6 chars)", type="password")
            new_role  = st.selectbox("Role", list(VALID_ROLES))
            reg_btn   = st.form_submit_button("✅ Create Account", use_container_width=True)
        if reg_btn:
            ok, msg = register_user(new_uname, new_pwd, new_role)
            if ok:
                log_event(new_uname.strip().lower(), new_role, USER_REGISTER,
                          {"registered_by": st.session_state.get("user", {}).get("username", "admin")})
            (st.success if ok else st.error)(msg)

        st.divider()
        st.markdown("#### 👥 All Players & Passwords")
        users_with_pwd = get_all_users_with_passwords()
        users_df = pd.DataFrame(users_with_pwd)
        st.dataframe(users_df, use_container_width=True, hide_index=True)

        # Download players table as CSV
        csv_data = users_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export Players List (.csv)",
            data=csv_data,
            file_name="players_list.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.divider()
        st.markdown("#### 🗑️ Delete Player")
        users_list = list_users()
        del_names = [u["username"] for u in users_list if u["username"] != "admin"]
        if del_names:
            with st.form("del_form"):
                del_target = st.selectbox("Select user to delete", del_names)
                del_btn = st.form_submit_button("Delete User", use_container_width=True)
            if del_btn:
                ok, msg = delete_user(del_target)
                if ok:
                    admin_user = st.session_state.get("user", {})
                    log_event(admin_user.get("username","admin"),
                              admin_user.get("role","admin"),
                              USER_DELETE, {"deleted_user": del_target})
                (st.success if ok else st.error)(msg)
                st.rerun()
        else:
            st.info("No deletable users found.")


def show_change_password_panel(username: str):
    """Change-password panel shown in the sidebar for all players."""
    with st.sidebar.expander("🔒 Change My Password", expanded=False):
        with st.form("chpwd_form"):
            old_pwd  = st.text_input("Current Password", type="password")
            new_pwd  = st.text_input("New Password",     type="password")
            new_pwd2 = st.text_input("Confirm New Password", type="password")
            chg_btn  = st.form_submit_button("Change Password", use_container_width=True)
        if chg_btn:
            if new_pwd != new_pwd2:
                st.error("New passwords do not match.")
            else:
                ok, msg = change_password(username, old_pwd, new_pwd)
                if ok:
                    log_event(username, role, PASSWORD_CHANGE, {})
                (st.success if ok else st.error)(msg)


def main():
    # ── Auth gate ──────────────────────────────────────────────────────────────
    if "user" not in st.session_state:
        show_login_page()
        st.stop()

    user     = st.session_state["user"]
    username = user["username"]
    role     = user["role"]
    role_label = ROLE_LABELS.get(role, role)

    st.title("⚽ AI-Based Football Tactical Performance Analyzer")
    st.caption(f"Logged in as **{username}** · {role_label}")

    engine  = TacticalAnalyzerEngine()
    ai_gen  = TacticalAIInsightGenerator()

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"👤 **{username}** · {role_label}")
        if st.button("🚪 Log Out", use_container_width=True):
            log_event(username, role, LOGOUT, {})
            del st.session_state["user"]
            st.rerun()
        st.divider()
        st.header("📂 Match Data Input")
        data_mode = st.radio("Select Data Source", ["Sample Match Dataset", "Upload Your Own Files"])

        if data_mode == "Sample Match Dataset":
            match_info, events_df = engine.load_events_from_json("data/sample_match_events.json")
            tracking_df = engine.load_tracking_from_csv("data/sample_tracking.csv")

        else:
            st.markdown("#### Step 1 — Download Templates")
            st.download_button(
                label="⬇️ Download Events Template (.json)",
                data=json.dumps(EVENTS_TEMPLATE, indent=2),
                file_name="match_events_template.json",
                mime="application/json",
                use_container_width=True,
            )
            st.download_button(
                label="⬇️ Download Tracking Template (.csv)",
                data=TRACKING_TEMPLATE_ROWS,
                file_name="tracking_template.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.markdown("#### Step 2 — Upload Your Files")
            ev_file = st.file_uploader("Upload Match Events (.json)", type=["json"])
            tr_file = st.file_uploader("Upload Player Tracking (.csv)", type=["csv"])

            if ev_file and tr_file:
                raw        = json.load(ev_file)
                match_info = raw.get("match_info", {"home_team": "Home", "away_team": "Away"})
                events_df  = pd.DataFrame(raw.get("events", []))
                tracking_df = pd.read_csv(tr_file)

                # Validate columns
                validate_events(events_df)
                validate_tracking(tracking_df)

                # Log file uploads (only once per new upload using session flag)
                upload_key = f"logged_upload_{ev_file.name}_{tr_file.name}"
                if upload_key not in st.session_state:
                    log_event(username, role, FILE_UPLOAD, {
                        "events_file":   ev_file.name,
                        "tracking_file": tr_file.name,
                        "events_rows":   len(events_df),
                        "tracking_rows": len(tracking_df),
                        "match":         f"{match_info.get('home_team','?')} vs {match_info.get('away_team','?')}",
                    })
                    st.session_state[upload_key] = True

                st.success(f"✅ Loaded **{len(events_df)}** events & **{len(tracking_df)}** tracking rows")
                st.info(f"🏟️ **{match_info.get('home_team','?')}** vs **{match_info.get('away_team','?')}**")
            else:
                st.info("Fill the templates with your match data, then upload both files here.")
                st.markdown("""
**Events JSON fields required:**
`event_id`, `minute`, `team`, `player`, `recipient`, `type` *(Pass/Shot)*, `outcome`, `x`, `y`, `end_x`, `end_y`

**Tracking CSV columns required:**
`frame`, `minute`, `player`, `role` *(GK/DEF/MID/FWD)*, `x`, `y`, `speed_mps`
                """)
                st.stop()

    # ── Run Analysis ───────────────────────────────────────────────────────────
    results  = engine.run_full_analysis(events_df, tracking_df)
    passing  = results["passing_metrics"]
    movement = results["movement_metrics"]
    shooting = results["shooting_metrics"]

    # Log analysis run once per session per match
    analysis_key = f"logged_analysis_{match_info.get('match_id', 'sample')}"
    if analysis_key not in st.session_state:
        log_event(username, role, ANALYSIS_RUN, {
            "match_id":    match_info.get("match_id", "sample"),
            "home_team":   match_info.get("home_team", "?"),
            "away_team":   match_info.get("away_team", "?"),
            "data_source": data_mode,
        })
        st.session_state[analysis_key] = True

    # ── KPI Row ────────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Pass Accuracy",      f"{passing['pass_accuracy_pct']}%",        f"{passing['completed_passes']}/{passing['total_passes']} passes")
    c2.metric("Progressive Passes", passing["progressive_passes"],              "≥10m forward gain")
    c3.metric("Team Compactness",   f"{movement['team_compactness_m']} m",      f"Def Line: {movement['defensive_line_height_m']} m")
    c4.metric("Goals / Shots",      f"{shooting['goals']} / {shooting['total_shots']}", f"{shooting['shot_conversion_pct']}% conv.")
    c5.metric("Avg Team Speed",     f"{movement['avg_team_speed_mps']} m/s",    f"{len(movement['high_intensity_runners'])} high-intensity runners")

    st.divider()

    # ── Pitch Map + AI Brief ───────────────────────────────────────────────────
    left_col, right_col = st.columns([1.35, 1])
    with left_col:
        st.subheader("Tactical Pitch Map & Passing Network")
        fig = draw_pitch_network(passing["player_avg_positions"], passing["top_pass_links"], tracking_df)
        st.pyplot(fig)
        plt.close(fig)

    with right_col:
        st.subheader("AI Tactical Intelligence Brief")
        brief = ai_gen.generate_tactical_brief(match_info, results)
        st.markdown(brief)

    st.divider()

    # ── Pass Timeline ──────────────────────────────────────────────────────────
    st.subheader("📈 Pass Volume Timeline")
    timeline_fig = draw_pass_timeline(events_df)
    if timeline_fig:
        st.pyplot(timeline_fig)
        plt.close(timeline_fig)

    st.divider()

    # ── Tabs ───────────────────────────────────────────────────────────────────
    base_tabs = [
        "⚽ Shot Map",
        "📊 Flank & Passing Breakdown",
        "🏃 Player Movement & Speed",
    ]
    if can(role, "comparison"):
        base_tabs.append("👥 Player Comparison")
    base_tabs += ["📋 Raw Match Events", "⬇️ Export Report", "🔐 Activity Log"]
    if can(role, "anomaly"):
        base_tabs.append("🤖 Anomaly Detection")
    if can(role, "integrity"):
        base_tabs.append("🗂️ Dataset Integrity")
    if can(role, "cybersec"):
        base_tabs.append("🔒 Cybersecurity Dashboard")
    if can(role, "admin_dashboard"):
        base_tabs.append("🛡️ Admin Dashboard")

    all_tabs = st.tabs(base_tabs)
    _idx = 0
    def _next():
        nonlocal _idx
        t = all_tabs[_idx]; _idx += 1; return t

    tab1  = _next()   # Shot Map
    tab2  = _next()   # Flank & Passing
    tab3  = _next()   # Player Movement
    tab4  = _next() if can(role, "comparison")     else None   # Player Comparison
    tab5  = _next()   # Raw Events
    tab6  = _next()   # Export Report
    tab7  = _next()   # Activity Log
    tab8  = _next() if can(role, "anomaly")        else None   # Anomaly Detection
    tab10 = _next() if can(role, "integrity")      else None   # Dataset Integrity
    tab11 = _next() if can(role, "cybersec")       else None   # Cybersecurity Dashboard
    tab9  = _next() if can(role, "admin_dashboard") else None  # Admin Dashboard

    # ── Tab 1: Shot Map ────────────────────────────────────────────────────────
    with tab1:
        st.subheader("Shot Map")
        shot_fig = draw_shot_map(events_df)
        st.pyplot(shot_fig)
        plt.close(shot_fig)
        shots_df = events_df[events_df["type"] == "Shot"][["minute", "player", "outcome", "x", "y"]].reset_index(drop=True)
        st.dataframe(shots_df, use_container_width=True, hide_index=True)

    # ── Tab 2: Flank & Passing ─────────────────────────────────────────────────
    with tab2:
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Pass Share & Accuracy by Pitch Flank**")
            flank_table = pd.DataFrame({
                "Flank": ["Left", "Central", "Right"],
                "Pass Share (%)": [
                    passing["flank_distribution_pct"]["Left"],
                    passing["flank_distribution_pct"]["Central"],
                    passing["flank_distribution_pct"]["Right"],
                ],
                "Completion Rate (%)": [
                    passing["flank_accuracy_pct"]["Left"],
                    passing["flank_accuracy_pct"]["Central"],
                    passing["flank_accuracy_pct"]["Right"],
                ],
            })
            st.dataframe(flank_table, use_container_width=True, hide_index=True)
        with col_b:
            st.write("**Top Passing Combinations**")
            st.dataframe(pd.DataFrame(passing["top_pass_links"]), use_container_width=True, hide_index=True)

    # ── Tab 3: Player Movement ─────────────────────────────────────────────────
    with tab3:
        st.dataframe(pd.DataFrame(movement["player_movement_summary"]), use_container_width=True, hide_index=True)

    # ── Tab 4: Player Comparison ───────────────────────────────────────────────
    if tab4 is not None:
      with tab4:
        st.subheader("👥 Player Comparison")
        st.caption("Select any two players from this match to compare their passing, shooting, and physical stats side-by-side.")

        player_stats_df = build_player_stats(events_df, tracking_df)

        all_players = player_stats_df["Player"].tolist()
        if len(all_players) < 2:
            st.info("Need at least 2 players in the data to compare.")
        else:
            sel_col1, sel_col2 = st.columns(2)
            default_p1 = all_players[0]
            default_p2 = all_players[1] if len(all_players) > 1 else all_players[0]
            p1 = sel_col1.selectbox("🔴 Player 1", all_players, index=0)
            p2 = sel_col2.selectbox("🔵 Player 2", all_players, index=min(1, len(all_players) - 1))

            if p1 == p2:
                st.warning("Please select two different players.")
            else:
                # ── KPI diff cards ────────────────────────────────────────────
                p1_row = player_stats_df[player_stats_df["Player"] == p1].iloc[0]
                p2_row = player_stats_df[player_stats_df["Player"] == p2].iloc[0]

                st.markdown(f"#### 📋 Head-to-Head Stats: **{p1}** vs **{p2}**")
                k1, k2, k3, k4, k5, k6 = st.columns(6)
                def delta(a, b): return f"+{round(a-b,1)}" if a >= b else str(round(a-b,1))
                k1.metric("Goals",            int(p1_row["Goals"]),                delta(p1_row["Goals"],            p2_row["Goals"]))
                k2.metric("Assists",           int(p1_row["Assists"]),              delta(p1_row["Assists"],          p2_row["Assists"]))
                k3.metric("Pass Acc (%)",      p1_row["Pass Accuracy (%)"],         delta(p1_row["Pass Accuracy (%)"],p2_row["Pass Accuracy (%)"]))
                k4.metric("Prog. Passes",      int(p1_row["Progressive Passes"]),   delta(p1_row["Progressive Passes"],p2_row["Progressive Passes"]))
                k5.metric("Shots on Target",   int(p1_row["Shots on Target"]),      delta(p1_row["Shots on Target"], p2_row["Shots on Target"]))
                k6.metric("Avg Speed (m/s)",   p1_row["Avg Speed (m/s)"],           delta(p1_row["Avg Speed (m/s)"], p2_row["Avg Speed (m/s)"]))

                st.markdown(f"*Δ shown for **{p1}** relative to **{p2}***")
                st.divider()

                # ── Charts ────────────────────────────────────────────────────
                chart_l, chart_r = st.columns([1, 1.6])
                with chart_l:
                    radar_fig = draw_radar_comparison(player_stats_df, p1, p2)
                    st.pyplot(radar_fig)
                    plt.close(radar_fig)
                with chart_r:
                    bar_fig = draw_comparison_bars(player_stats_df, p1, p2)
                    if bar_fig:
                        st.pyplot(bar_fig)
                        plt.close(bar_fig)

                st.divider()

                # ── Full stat table ───────────────────────────────────────────
                st.markdown("#### 📊 Full Stats Table")
                compare_df = player_stats_df[player_stats_df["Player"].isin([p1, p2])].set_index("Player").T
                compare_df.index.name = "Metric"
                st.dataframe(compare_df, use_container_width=True)

                # ── All players summary ───────────────────────────────────────
                with st.expander("📋 Full Squad Stats Table"):
                    st.dataframe(player_stats_df, use_container_width=True, hide_index=True)

    # ── Tab 5: Raw Events ──────────────────────────────────────────────────────
    with tab5:
        st.dataframe(events_df, use_container_width=True, hide_index=True)

    # ── Tab 6: Export Report ───────────────────────────────────────────────────
    with tab6:
        st.subheader("Export Full Analysis Report")
        st.write("Download a complete Excel workbook with all metrics, raw events, pass links and player movement data.")
        try:
            excel_buf = build_export_report(match_info, results, events_df)
            home = match_info.get("home_team", "Home").replace(" ", "_")
            away = match_info.get("away_team", "Away").replace(" ", "_")
            dl_clicked = st.download_button(
                label="⬇️ Download Analysis Report (.xlsx)",
                data=excel_buf,
                file_name=f"tactical_report_{home}_vs_{away}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
            if dl_clicked:
                log_event(username, role, DOWNLOAD, {
                    "file": f"tactical_report_{home}_vs_{away}.xlsx",
                    "type": "analysis_report",
                })
        except ImportError:
            st.warning("Install `openpyxl` to enable Excel export:  `pip install openpyxl`")

    # ── Tab 7: Activity Log ────────────────────────────────────────────────────
    with tab7:
        st.subheader("🔐 Security Activity Log")

        if can(role, "activity_all"):
            st.caption(f"{role_label} view — showing all player activity across the system.")
            logs = read_logs()
        else:
            st.caption(f"{role_label} view — showing your own activity only ({username}).")
            logs = read_logs(username=username)

        if not logs:
            st.info("No activity recorded yet.")
        else:
            log_df = pd.DataFrame(logs)
            # Expand detail dict into readable string
            log_df["detail"] = log_df["detail"].apply(
                lambda d: ", ".join(f"{k}={v}" for k, v in d.items()) if isinstance(d, dict) else str(d)
            )

            # ── Action type filter ─────────────────────────────────────────
            all_actions = sorted(log_df["action"].unique().tolist())
            chosen_actions = st.multiselect(
                "Filter by Action", all_actions, default=all_actions
            )
            filtered_df = log_df[log_df["action"].isin(chosen_actions)]

            # ── Summary badges ─────────────────────────────────────────────
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Total Events",   len(log_df))
            s2.metric("Login Events",   int((log_df["action"] == LOGIN).sum()))
            s3.metric("Failed Logins",  int((log_df["action"] == FAILED_LOGIN).sum()))
            s4.metric("File Uploads",   int((log_df["action"] == FILE_UPLOAD).sum()))

            st.dataframe(
                filtered_df[["timestamp", "username", "role", "action", "detail"]],
                use_container_width=True,
                hide_index=True,
            )

            # ── Export log as CSV ──────────────────────────────────────────
            csv_buf = filtered_df.to_csv(index=False).encode("utf-8")
            log_dl = st.download_button(
                label="⬇️ Export Activity Log (.csv)",
                data=csv_buf,
                file_name="activity_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if log_dl:
                log_event(username, role, DOWNLOAD,
                          {"file": "activity_log.csv", "type": "activity_log_export"})

            # ── Admin-only: clear log ──────────────────────────────────────
            if can(role, "activity_all"):
                st.divider()
                if st.button("🗑️ Clear Entire Activity Log", type="secondary"):
                    log_event(username, role, "LOG_CLEARED",
                              {"cleared_by": username})
                    clear_logs()
                    st.success("Activity log cleared.")
                    st.rerun()

    # ── Tab 8: Anomaly Detection ───────────────────────────────────────────────
    if tab8 is not None:
      with tab8:
        st.subheader("🤖 AI-Based Anomaly Detection")
        st.caption(
            "Uses **Isolation Forest** to flag statistically unusual patterns in player stats, "
            "match events, and tracking data. Flagged records are **not proof of wrongdoing** — "
            "they are outliers that warrant human review."
        )

        # Build player stats needed for player-level detection
        player_stats_df = build_player_stats(events_df, tracking_df)

        # ── Run all detectors ──────────────────────────────────────────────
        with st.spinner("Running anomaly detection models…"):
            player_anom_df   = detect_player_anomalies(player_stats_df)
            event_anom_df    = detect_event_anomalies(events_df)
            tracking_anom_df = detect_tracking_anomalies(tracking_df)
            match_findings   = detect_match_stat_anomalies(passing, movement, shooting)

        n_player   = int(player_anom_df["anomaly_flag"].sum())   if not player_anom_df.empty   else 0
        n_event    = len(event_anom_df)
        n_tracking = len(tracking_anom_df)
        n_match    = len(match_findings)

        # ── Summary KPI strip ─────────────────────────────────────────────
        ka, kb, kc, kd = st.columns(4)
        ka.metric("🧑 Player Outliers",    n_player,   help="Players with unusual combined stat profiles")
        kb.metric("⚡ Event Outliers",      n_event,    help="Individual passes/shots with unusual spatial patterns")
        kc.metric("📡 Tracking Outliers",   n_tracking, help="Tracking frames with implausible position/speed")
        kd.metric("📊 Stat-Level Warnings", n_match,    help="Rule-based checks on aggregated match metrics")

        st.divider()

        # ── 1. Match-level stat checks ─────────────────────────────────────
        st.markdown("### 📊 Match-Level Stat Checks (Rule-Based)")
        if not match_findings:
            st.success("✅ No suspicious aggregated match statistics detected.")
        else:
            mf_df = pd.DataFrame(match_findings)
            # colour severity
            def _sev_icon(s): return "🔴" if s == "critical" else "🟡"
            mf_df["Severity"] = mf_df["Severity"].apply(lambda s: f"{_sev_icon(s)} {s.upper()}")
            st.dataframe(mf_df, use_container_width=True, hide_index=True)

        st.divider()

        # ── 2. Player-level anomalies ──────────────────────────────────────
        st.markdown("### 🧑 Player-Level Anomalies (Isolation Forest)")
        flagged_players = player_anom_df[player_anom_df["anomaly_flag"]] if not player_anom_df.empty else pd.DataFrame()
        if flagged_players.empty:
            st.success("✅ No unusual player profiles detected.")
        else:
            st.warning(
                f"⚠️ **{len(flagged_players)} player(s)** have stat profiles that deviate significantly "
                "from the squad average. This may reflect natural specialisation (e.g. a goalkeeper vs attackers). "
                "Review the notes below."
            )
            display_cols = [c for c in [
                "Player", "Total Passes", "Pass Accuracy (%)", "Goals",
                "Avg Speed (m/s)", "Peak Speed (m/s)", "anomaly_score", "review_note",
            ] if c in flagged_players.columns]
            st.dataframe(flagged_players[display_cols], use_container_width=True, hide_index=True)

        with st.expander("📋 All Players — Anomaly Scores"):
            if not player_anom_df.empty:
                disp = player_anom_df[["Player", "anomaly_score", "anomaly_flag", "review_note"]].sort_values(
                    "anomaly_score"
                )
                st.dataframe(disp, use_container_width=True, hide_index=True)

        st.divider()

        # ── 3. Event-level anomalies ───────────────────────────────────────
        st.markdown("### ⚡ Event-Level Anomalies (Isolation Forest)")
        if event_anom_df.empty:
            st.success("✅ No unusual individual events detected.")
        else:
            st.warning(
                f"⚠️ **{len(event_anom_df)} event(s)** have unusual spatial or outcome patterns. "
                "Long backward passes, shots from extreme angles, or out-of-bounds coordinates "
                "may indicate data quality issues."
            )
            st.dataframe(event_anom_df, use_container_width=True, hide_index=True)

            # Scatter plot of flagged events on pitch outline
            fig_ev, ax_ev = plt.subplots(figsize=(9, 5.5))
            ax_ev.set_facecolor("#1b4d2e")
            ax_ev.add_patch(patches.Rectangle(
                (0, 0), 105, 68, linewidth=2, edgecolor="white", facecolor="none"
            ))
            ax_ev.plot([52.5, 52.5], [0, 68], color="white", linewidth=1.2)

            # Normal events (grey)
            normal_ev = events_df.copy()
            for col in ["x", "y"]:
                normal_ev[col] = pd.to_numeric(normal_ev[col], errors="coerce").fillna(0)
            ax_ev.scatter(normal_ev["x"], normal_ev["y"], c="#888888", s=40, alpha=0.4, label="Normal")

            # Flagged events (red)
            ax_ev.scatter(
                event_anom_df["x"], event_anom_df["y"],
                c="#ef476f", s=120, edgecolors="white", linewidth=0.8, zorder=5, label="Flagged"
            )
            for _, r in event_anom_df.iterrows():
                ax_ev.annotate(
                    str(r.get("player", "")),
                    (r["x"], r["y"]),
                    textcoords="offset points", xytext=(4, 4),
                    color="white", fontsize=7,
                )
            ax_ev.set_xlim(-2, 107)
            ax_ev.set_ylim(-2, 70)
            ax_ev.set_xlabel("Attacking Direction →")
            ax_ev.set_ylabel("Pitch Width (m)")
            ax_ev.set_title("Flagged Event Locations", color="#111827", fontsize=11, fontweight="bold")
            ax_ev.legend(loc="upper left", fontsize=8, framealpha=0.4,
                         labelcolor="white", facecolor="#1b4d2e")
            plt.tight_layout()
            st.pyplot(fig_ev)
            plt.close(fig_ev)

        st.divider()

        # ── 4. Tracking-level anomalies ────────────────────────────────────
        st.markdown("### 📡 Tracking-Level Anomalies (Isolation Forest)")
        if tracking_anom_df.empty:
            st.success("✅ No unusual tracking frames detected.")
        else:
            st.warning(
                f"⚠️ **{len(tracking_anom_df)} tracking frame(s)** contain implausible position "
                "or speed values. These may be sensor glitches or data entry errors."
            )
            st.dataframe(tracking_anom_df, use_container_width=True, hide_index=True)

        st.divider()

        # ── Disclaimer ─────────────────────────────────────────────────────
        st.info(
            "**ℹ️ Important:** Anomaly scores measure statistical deviation only. "
            "A flagged player or event is **not** an accusation of fraud, cheating, or malicious "
            "behaviour. Unusual statistics are common in football due to positional roles, "
            "small sample sizes, or data collection artefacts. All findings require qualified "
            "human review before any conclusions are drawn."
        )

    # ── Tab 9: Admin Dashboard ─────────────────────────────────────────────────
    if tab9 is not None:
        with tab9:
            st.subheader("🛡️ Admin Dashboard")
            st.caption("Full system overview — visible to admin only.")

            # ── Summary KPIs ───────────────────────────────────────────────
            all_users_pwd  = get_all_users_with_passwords()
            all_logs       = read_logs()
            total_users    = len(all_users_pwd)
            total_logins   = sum(1 for l in all_logs if l.get("action") == "LOGIN")
            failed_logins  = sum(1 for l in all_logs if l.get("action") == "FAILED_LOGIN")
            total_uploads  = sum(1 for l in all_logs if l.get("action") == "FILE_UPLOAD")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("👥 Total Users",    total_users)
            m2.metric("✅ Total Logins",   total_logins)
            m3.metric("❌ Failed Logins",  failed_logins)
            m4.metric("📂 File Uploads",   total_uploads)

            st.divider()

            # ── All Users & Passwords ──────────────────────────────────────
            st.markdown("### 👥 All Registered Players")
            users_df = pd.DataFrame(all_users_pwd)
            st.dataframe(users_df, use_container_width=True, hide_index=True)

            col_dl, col_reg = st.columns(2)
            with col_dl:
                csv_users = users_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Export Players (.csv)",
                    data=csv_users,
                    file_name="players_list.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with col_reg:
                with st.expander("➕ Create New Player Account"):
                    with st.form("admin_dash_reg_form"):
                        d_uname = st.text_input("Player Name", key="d_uname")
                        d_pwd   = st.text_input("Password (min 6 chars)", type="password", key="d_pwd")
                        d_role  = st.selectbox("Role", list(VALID_ROLES), key="d_role")
                        d_btn   = st.form_submit_button("✅ Create Account", use_container_width=True)
                    if d_btn:
                        ok, msg = register_user(d_uname, d_pwd, d_role)
                        if ok:
                            log_event(d_uname.strip().lower(), d_role, USER_REGISTER,
                                      {"registered_by": username})
                        (st.success if ok else st.error)(msg)
                        if ok:
                            st.rerun()

            st.divider()

            # ── Delete User ────────────────────────────────────────────────
            st.markdown("### 🗑️ Delete a Player")
            del_opts = [u["Player Name"] for u in all_users_pwd if u["Player Name"] != "admin"]
            if del_opts:
                with st.form("admin_dash_del_form"):
                    del_pick = st.selectbox("Select user to delete", del_opts)
                    del_confirm = st.form_submit_button("🗑️ Delete Selected User", use_container_width=True)
                if del_confirm:
                    ok, msg = delete_user(del_pick)
                    if ok:
                        log_event(username, role, USER_DELETE, {"deleted_user": del_pick})
                    (st.success if ok else st.error)(msg)
                    if ok:
                        st.rerun()
            else:
                st.info("No users available to delete.")

            st.divider()

            # ── Full Activity Log ──────────────────────────────────────────
            st.markdown("### 🔐 Full Activity Log (All Players)")
            if not all_logs:
                st.info("No activity recorded yet.")
            else:
                log_df = pd.DataFrame(all_logs)
                log_df["detail"] = log_df["detail"].apply(
                    lambda d: ", ".join(f"{k}={v}" for k, v in d.items()) if isinstance(d, dict) else str(d)
                )
                # Filter controls
                fcol1, fcol2 = st.columns(2)
                with fcol1:
                    action_opts = sorted(log_df["action"].unique().tolist())
                    sel_actions = st.multiselect("Filter by Action", action_opts, default=action_opts, key="adm_act")
                with fcol2:
                    user_opts = ["All Users"] + sorted(log_df["username"].unique().tolist())
                    sel_user  = st.selectbox("Filter by User", user_opts, key="adm_usr")

                filtered = log_df[log_df["action"].isin(sel_actions)]
                if sel_user != "All Users":
                    filtered = filtered[filtered["username"] == sel_user]

                st.dataframe(
                    filtered[["timestamp", "username", "role", "action", "detail"]],
                    use_container_width=True, hide_index=True,
                )

                log_csv = filtered.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Export Activity Log (.csv)",
                    data=log_csv,
                    file_name="activity_log_admin.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                st.divider()
                if st.button("🗑️ Clear Entire Activity Log", type="secondary", key="adm_clr"):
                    log_event(username, role, "LOG_CLEARED", {"cleared_by": username})
                    clear_logs()
                    st.success("Activity log cleared.")
                    st.rerun()

    # ── Tab 10: Dataset Integrity Checker ─────────────────────────────────────
    if tab10 is not None:
        with tab10:
            st.subheader("🗂️ Football Dataset Integrity Checker")
            st.caption("Validates uploaded match events and tracking data for completeness, duplicates, and outliers.")

            issues_found = []

            # ── Events checks ─────────────────────────────────────────────
            st.markdown("### 📋 Match Events Integrity")
            ev = events_df.copy()

            # 1. Missing required fields
            req_ev = ["event_id","minute","player","type","outcome","x","y","end_x","end_y"]
            missing_ev = [c for c in req_ev if c not in ev.columns]
            if missing_ev:
                st.error(f"❌ Missing required columns: **{', '.join(missing_ev)}**")
                issues_found.append(f"Events: missing columns {missing_ev}")
            else:
                st.success("✅ All required event columns present")

            # 2. Null values
            null_counts = ev[req_ev].isnull().sum()
            null_cols = null_counts[null_counts > 0]
            if not null_cols.empty:
                st.warning(f"⚠️ Null values found: {null_cols.to_dict()}")
                issues_found.append(f"Events: null values in {null_cols.index.tolist()}")
            else:
                st.success("✅ No null values in required event fields")

            # 3. Duplicate event IDs
            if "event_id" in ev.columns:
                dupes = ev[ev.duplicated("event_id", keep=False)]
                if not dupes.empty:
                    st.warning(f"⚠️ {len(dupes)} duplicate event_id rows found")
                    st.dataframe(dupes[["event_id","minute","player","type"]].head(10), use_container_width=True, hide_index=True)
                    issues_found.append(f"Events: {len(dupes)} duplicate event_ids")
                else:
                    st.success("✅ No duplicate event IDs")

            # 4. Coordinate range check
            for col, lo, hi in [("x",0,105),("y",0,68),("end_x",0,105),("end_y",0,68)]:
                if col in ev.columns:
                    oob = ev[(pd.to_numeric(ev[col],errors="coerce") < lo) | (pd.to_numeric(ev[col],errors="coerce") > hi)]
                    if not oob.empty:
                        st.warning(f"⚠️ {len(oob)} events with `{col}` outside pitch bounds [{lo},{hi}]")
                        issues_found.append(f"Events: {len(oob)} out-of-bounds {col} values")

            # 5. Invalid event types
            if "type" in ev.columns:
                valid_types = {"Pass","Shot"}
                bad_types = set(ev["type"].dropna().unique()) - valid_types
                if bad_types:
                    st.warning(f"⚠️ Unknown event types: {bad_types}")
                    issues_found.append(f"Events: unknown types {bad_types}")
                else:
                    st.success("✅ All event types valid (Pass / Shot)")

            # 6. Minute range
            if "minute" in ev.columns:
                bad_min = ev[(pd.to_numeric(ev["minute"],errors="coerce") < 0) | (pd.to_numeric(ev["minute"],errors="coerce") > 120)]
                if not bad_min.empty:
                    st.warning(f"⚠️ {len(bad_min)} events with minute outside [0,120]")
                    issues_found.append(f"Events: {len(bad_min)} invalid minute values")
                else:
                    st.success("✅ All minute values in valid range")

            st.markdown(f"**Events summary:** {len(ev)} total events | {ev['type'].value_counts().to_dict() if 'type' in ev.columns else 'N/A'}")

            st.divider()

            # ── Tracking checks ────────────────────────────────────────────
            st.markdown("### 📡 Player Tracking Integrity")
            tr = tracking_df.copy()

            req_tr = ["frame","minute","player","role","x","y","speed_mps"]
            missing_tr = [c for c in req_tr if c not in tr.columns]
            if missing_tr:
                st.error(f"❌ Missing required columns: **{', '.join(missing_tr)}**")
                issues_found.append(f"Tracking: missing columns {missing_tr}")
            else:
                st.success("✅ All required tracking columns present")

            if not tr.empty:
                null_tr = tr[req_tr].isnull().sum()
                null_tr_cols = null_tr[null_tr > 0]
                if not null_tr_cols.empty:
                    st.warning(f"⚠️ Null values: {null_tr_cols.to_dict()}")
                    issues_found.append(f"Tracking: null values in {null_tr_cols.index.tolist()}")
                else:
                    st.success("✅ No null values in tracking fields")

                # Speed sanity
                if "speed_mps" in tr.columns:
                    sp = pd.to_numeric(tr["speed_mps"], errors="coerce")
                    neg_spd = (sp < 0).sum()
                    hi_spd  = (sp > 11.5).sum()
                    if neg_spd:
                        st.error(f"❌ {neg_spd} negative speed values detected")
                        issues_found.append(f"Tracking: {neg_spd} negative speeds")
                    elif hi_spd:
                        st.warning(f"⚠️ {hi_spd} frames with speed > 11.5 m/s (above human sprint limit)")
                        issues_found.append(f"Tracking: {hi_spd} super-human speeds")
                    else:
                        st.success("✅ All speed values within physiological range")

                # Role validity
                if "role" in tr.columns:
                    valid_roles = {"GK","DEF","MID","FWD"}
                    bad_roles = set(tr["role"].dropna().unique()) - valid_roles
                    if bad_roles:
                        st.warning(f"⚠️ Unknown player roles: {bad_roles}")
                        issues_found.append(f"Tracking: unknown roles {bad_roles}")
                    else:
                        st.success("✅ All player roles valid (GK/DEF/MID/FWD)")

                # Coordinate bounds
                for col, lo, hi in [("x",0,105),("y",0,68)]:
                    if col in tr.columns:
                        oob = (pd.to_numeric(tr[col],errors="coerce").lt(lo) | pd.to_numeric(tr[col],errors="coerce").gt(hi)).sum()
                        if oob:
                            st.warning(f"⚠️ {oob} tracking rows with `{col}` outside pitch bounds")
                            issues_found.append(f"Tracking: {oob} out-of-bounds {col}")

                st.markdown(f"**Tracking summary:** {len(tr)} rows | {tr['player'].nunique() if 'player' in tr.columns else 0} unique players | {tr['frame'].nunique() if 'frame' in tr.columns else 0} frames")

            st.divider()

            # ── Overall result ─────────────────────────────────────────────
            st.markdown("### 📊 Integrity Report Summary")
            if not issues_found:
                st.success("✅ **Dataset is clean** — no integrity issues detected.")
            else:
                st.error(f"❌ **{len(issues_found)} issue(s) found:**")
                for i, iss in enumerate(issues_found, 1):
                    st.markdown(f"{i}. {iss}")

            # Export integrity report
            report_lines = ["FOOTBALL DATASET INTEGRITY REPORT", "="*40]
            report_lines += [f"Events rows: {len(ev)}", f"Tracking rows: {len(tr)}",
                             f"Issues found: {len(issues_found)}", ""]
            report_lines += (issues_found if issues_found else ["No issues found."])
            st.download_button(
                "⬇️ Download Integrity Report (.txt)",
                data="\n".join(report_lines).encode("utf-8"),
                file_name="dataset_integrity_report.txt",
                mime="text/plain",
                use_container_width=True,
            )

    # ── Tab 11: Cybersecurity Dashboard ───────────────────────────────────────
    if tab11 is not None:
        with tab11:
            st.subheader("🔒 Cybersecurity Dashboard")
            st.caption("Real-time overview of all 5 security features — authentication, integrity, anomalies, activity logs, and access control.")

            all_logs = read_logs()
            all_players = get_all_users_with_passwords()
            log_df = pd.DataFrame(all_logs) if all_logs else pd.DataFrame(columns=["timestamp","username","role","action","detail"])

            # ── Feature status cards ───────────────────────────────────────
            st.markdown("### ✅ Security Feature Status")
            f1, f2, f3, f4, f5 = st.columns(5)
            f1.metric("🔑 Secure Login",      "ACTIVE",  "SHA-256 + salt hashing")
            f2.metric("🗂️ Integrity Checker", "ACTIVE",  "13 validation checks")
            f3.metric("🤖 Anomaly Detection", "ACTIVE",  "Isolation Forest ML")
            f4.metric("📋 Activity Logging",  "ACTIVE",  f"{len(all_logs)} events logged")
            f5.metric("👥 Role-Based Access", "ACTIVE",  "6 roles, 7 permissions")

            st.divider()

            # ── 5 Security feature summaries in 2 columns ──────────────────
            col_left, col_right = st.columns(2)

            with col_left:
                # 1. Authentication summary
                st.markdown("#### 🔑 1. Secure Login & Authentication")
                total_players  = len(all_players)
                role_counts = {}
                for p in all_players:
                    rk = p.get("Role Key", "unknown")
                    role_counts[rk] = role_counts.get(rk, 0) + 1
                st.markdown(f"- **Total registered players:** {total_players}")
                for rk, cnt in role_counts.items():
                    st.markdown(f"  - {ROLE_LABELS.get(rk, rk)}: {cnt}")
                st.markdown("- Password hashing: **SHA-256 + per-user salt**")
                st.markdown("- Self-registration: **analyst** role only")
                st.markdown("- Admin can assign: all 6 roles")

                st.divider()

                # 2. Dataset Integrity
                st.markdown("#### 🗂️ 2. Dataset Integrity Checker")
                ev_issues = 0
                tr_issues = 0
                for col in ["x","y","end_x","end_y"]:
                    if col in events_df.columns:
                        lo, hi = (0, 105) if "x" in col else (0, 68)
                        ev_issues += int((pd.to_numeric(events_df[col], errors="coerce").lt(lo) | pd.to_numeric(events_df[col], errors="coerce").gt(hi)).sum())
                if not tracking_df.empty and "speed_mps" in tracking_df.columns:
                    sp = pd.to_numeric(tracking_df["speed_mps"], errors="coerce")
                    tr_issues += int((sp > 11.5).sum()) + int((sp < 0).sum())
                total_issues = ev_issues + tr_issues
                if total_issues == 0:
                    st.success(f"✅ Dataset clean — 0 issues in {len(events_df)} events, {len(tracking_df)} tracking rows")
                else:
                    st.warning(f"⚠️ {total_issues} data quality issue(s) detected — see 🗂️ Dataset Integrity tab")

                st.divider()

                # 3. Anomaly Detection
                st.markdown("#### 🤖 3. AI Anomaly Detection")
                try:
                    ea = detect_event_anomalies(events_df)
                    ta = detect_tracking_anomalies(tracking_df)
                    mf = detect_match_stat_anomalies(passing, movement, shooting)
                    total_anom = len(ea) + len(ta) + len(mf)
                    if total_anom == 0:
                        st.success("✅ No anomalies detected in current dataset")
                    else:
                        st.warning(f"⚠️ {total_anom} anomaly flag(s): {len(ea)} events / {len(ta)} tracking / {len(mf)} match warnings")
                except Exception:
                    st.info("Run analysis to see anomaly detection results.")

            with col_right:
                # 4. Activity Log
                st.markdown("#### 📋 4. Security Activity Log")
                if not log_df.empty:
                    login_ok  = int((log_df["action"] == "LOGIN").sum())
                    login_bad = int((log_df["action"] == "FAILED_LOGIN").sum())
                    uploads   = int((log_df["action"] == "FILE_UPLOAD").sum())
                    downloads = int((log_df["action"] == "DOWNLOAD").sum())
                    st.markdown(f"- Total events logged: **{len(log_df)}**")
                    st.markdown(f"- Successful logins: **{login_ok}**")
                    st.markdown(f"- Failed login attempts: **{'🔴 ' if login_bad > 2 else ''}{login_bad}**")
                    st.markdown(f"- File uploads: **{uploads}**")
                    st.markdown(f"- Downloads: **{downloads}**")

                    if login_bad > 0:
                        st.warning(f"⚠️ {login_bad} failed login attempt(s) recorded — review 🔐 Activity Log tab")

                    # Recent 5 events
                    st.markdown("**Last 5 events:**")
                    recent = log_df.head(5)[["timestamp","username","action"]].reset_index(drop=True)
                    st.dataframe(recent, use_container_width=True, hide_index=True)
                else:
                    st.info("No activity recorded yet.")

                st.divider()

                # 5. Role-Based Access Control
                st.markdown("#### 👥 5. Role-Based Access Control")
                perm_names = ["analysis","comparison","anomaly","integrity","cybersec","admin_dashboard"]
                rbac_rows = []
                for r in VALID_ROLES:
                    row = {"Role": ROLE_LABELS.get(r, r)}
                    for p in perm_names:
                        row[p.replace("_"," ").title()] = "✅" if ROLE_PERMISSIONS[r].get(p) else "❌"
                    rbac_rows.append(row)
                st.dataframe(pd.DataFrame(rbac_rows), use_container_width=True, hide_index=True)

            st.divider()

            # ── Threat timeline chart ──────────────────────────────────────
            st.markdown("### 📈 Login Activity Timeline")
            if not log_df.empty and "timestamp" in log_df.columns:
                log_df["ts"] = pd.to_datetime(log_df["timestamp"], errors="coerce")
                log_df["hour"] = log_df["ts"].dt.strftime("%H:%M")
                login_events = log_df[log_df["action"].isin(["LOGIN","FAILED_LOGIN"])].copy()
                if not login_events.empty:
                    fig_tl, ax_tl = plt.subplots(figsize=(10, 3))
                    for action, color, label in [("LOGIN","#06d6a0","Successful Login"),("FAILED_LOGIN","#ef476f","Failed Login")]:
                        subset = login_events[login_events["action"] == action]
                        ax_tl.scatter(range(len(subset)), [action]*len(subset),
                                      c=color, s=120, label=label, zorder=5)
                    ax_tl.set_xlabel("Event sequence")
                    ax_tl.set_yticks(["LOGIN","FAILED_LOGIN"])
                    ax_tl.set_yticklabels(["Successful Login","Failed Login"])
                    ax_tl.set_title("Login Events (all sessions)", fontsize=11, fontweight="bold")
                    ax_tl.legend(fontsize=8)
                    ax_tl.grid(axis="x", linestyle="--", alpha=0.4)
                    plt.tight_layout()
                    st.pyplot(fig_tl)
                    plt.close(fig_tl)
                else:
                    st.info("No login events to plot yet.")
            else:
                st.info("No activity data available.")

    # ── Auth management panels (sidebar) ──────────────────────────────────────
    if can(role, "admin_dashboard"):
        show_admin_panel()
    show_change_password_panel(username)


if __name__ == "__main__":
    main()
