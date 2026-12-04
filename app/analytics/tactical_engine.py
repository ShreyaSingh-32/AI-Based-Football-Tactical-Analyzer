import json
import math
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np


class TacticalAnalyzerEngine:
    """Core analytics engine for football player movement, passing networks,
    and team tactical strength/weakness identification.
    """

    def __init__(self, pitch_length: float = 105.0, pitch_width: float = 68.0):
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width

    @staticmethod
    def load_events_from_json(filepath: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        match_info = raw.get("match_info", {})
        df = pd.DataFrame(raw.get("events", []))
        return match_info, df

    @staticmethod
    def load_tracking_from_csv(filepath: str) -> pd.DataFrame:
        return pd.read_csv(filepath)

    def compute_passing_metrics(self, events_df: pd.DataFrame) -> Dict[str, Any]:
        passes = events_df[events_df["type"] == "Pass"].copy()
        if passes.empty:
            return {
                "total_passes": 0,
                "completed_passes": 0,
                "pass_accuracy_pct": 0.0,
                "progressive_passes": 0,
                "flank_distribution_pct": {"Left": 0.0, "Central": 0.0, "Right": 0.0},
                "top_pass_links": [],
                "player_avg_positions": {}
            }

        completed = passes[passes["outcome"] == "Complete"]
        total_passes = int(len(passes))
        completed_count = int(len(completed))
        accuracy = round((completed_count / total_passes) * 100, 1) if total_passes else 0.0

        # Progressive pass: advances ball >= 10m toward opponent goal along x-axis
        completed = completed.copy()
        completed["dx"] = completed["end_x"] - completed["x"]
        progressive_passes = int((completed["dx"] >= 10.0).sum())

        # Flank distribution based on pitch width (0..68m)
        third_w = self.pitch_width / 3.0
        def classify_flank(y_val: float) -> str:
            if y_val < third_w:
                return "Left"
            elif y_val <= 2 * third_w:
                return "Central"
            return "Right"

        passes["flank"] = passes["y"].apply(classify_flank)
        flank_counts = passes["flank"].value_counts(normalize=True) * 100
        flank_dist = {
            "Left": round(float(flank_counts.get("Left", 0.0)), 1),
            "Central": round(float(flank_counts.get("Central", 0.0)), 1),
            "Right": round(float(flank_counts.get("Right", 0.0)), 1),
        }

        # Flank accuracy to spot weak side
        flank_acc = {}
        for flank_name in ["Left", "Central", "Right"]:
            sub = passes[passes["flank"] == flank_name]
            if len(sub) > 0:
                flank_acc[flank_name] = round(float((sub["outcome"] == "Complete").mean() * 100), 1)
            else:
                flank_acc[flank_name] = 0.0

        # Passing network edges
        links_df = (
            completed.dropna(subset=["recipient"])
            .groupby(["player", "recipient"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        top_links = links_df.to_dict(orient="records")

        # Average event positions per player
        avg_pos_df = passes.groupby("player")[["x", "y"]].mean().round(1)
        player_avg_positions = avg_pos_df.to_dict(orient="index")

        return {
            "total_passes": total_passes,
            "completed_passes": completed_count,
            "pass_accuracy_pct": accuracy,
            "progressive_passes": progressive_passes,
            "flank_distribution_pct": flank_dist,
            "flank_accuracy_pct": flank_acc,
            "top_pass_links": top_links,
            "player_avg_positions": player_avg_positions,
        }

    def compute_movement_metrics(self, tracking_df: pd.DataFrame) -> Dict[str, Any]:
        if tracking_df.empty:
            return {
                "avg_team_speed_mps": 0.0,
                "team_compactness_m": 0.0,
                "defensive_line_height_m": 0.0,
                "high_intensity_runners": [],
                "player_movement_summary": []
            }

        outfield = tracking_df[tracking_df["role"] != "GK"].copy()
        avg_speed = round(float(outfield["speed_mps"].mean()), 2)

        # Team compactness: average spread (std dev of x and y) across frames
        frame_spreads = []
        for _, grp in outfield.groupby("frame"):
            spread = math.sqrt(float(grp["x"].std(ddof=0) ** 2 + grp["y"].std(ddof=0) ** 2))
            frame_spreads.append(spread)
        compactness = round(float(np.mean(frame_spreads)), 2) if frame_spreads else 0.0

        # Defensive line height: mean x of DEF players
        defenders = outfield[outfield["role"] == "DEF"]
        def_line_height = round(float(defenders["x"].mean()), 1) if not defenders.empty else 0.0

        player_summary = (
            outfield.groupby(["player", "role"])
            .agg(
                avg_x=("x", "mean"),
                avg_y=("y", "mean"),
                avg_speed_mps=("speed_mps", "mean"),
                peak_speed_mps=("speed_mps", "max"),
            )
            .reset_index()
            .round(2)
            .sort_values("avg_speed_mps", ascending=False)
        )

        high_intensity = player_summary[player_summary["avg_speed_mps"] >= 5.0]["player"].tolist()

        return {
            "avg_team_speed_mps": avg_speed,
            "team_compactness_m": compactness,
            "defensive_line_height_m": def_line_height,
            "high_intensity_runners": high_intensity,
            "player_movement_summary": player_summary.to_dict(orient="records"),
        }

    def compute_shooting_metrics(self, events_df: pd.DataFrame) -> Dict[str, Any]:
        shots = events_df[events_df["type"] == "Shot"]
        total_shots = int(len(shots))
        goals = int((shots["outcome"] == "Goal").sum()) if total_shots else 0
        on_target = int(shots["outcome"].isin(["Goal", "On Target", "Saved"]).sum()) if total_shots else 0
        return {
            "total_shots": total_shots,
            "shots_on_target": on_target,
            "goals": goals,
            "shot_conversion_pct": round((goals / total_shots) * 100, 1) if total_shots else 0.0,
        }

    def evaluate_tactical_profile(
        self,
        passing: Dict[str, Any],
        movement: Dict[str, Any],
        shooting: Dict[str, Any],
    ) -> Dict[str, List[str]]:
        strengths: List[str] = []
        weaknesses: List[str] = []
        recommendations: List[str] = []

        # Passing evaluation
        if passing["pass_accuracy_pct"] >= 80.0:
            strengths.append(
                f"High ball retention ({passing['pass_accuracy_pct']}% pass accuracy) enabling sustained build-up play."
            )
        else:
            weaknesses.append(
                f"Turnover vulnerability in possession ({passing['pass_accuracy_pct']}% pass accuracy)."
            )

        if passing["progressive_passes"] >= 8:
            strengths.append(
                f"Strong vertical progression ({passing['progressive_passes']} progressive passes breaking opposition lines)."
            )

        # Flank asymmetry & vulnerability
        flank_dist = passing.get("flank_distribution_pct", {})
        flank_acc = passing.get("flank_accuracy_pct", {})
        if flank_dist.get("Left", 0) - flank_dist.get("Right", 0) >= 20:
            strengths.append(
                f"Overload dominance on the left flank ({flank_dist['Left']}% share, {flank_acc.get('Left', 0)}% accuracy)."
            )
        if flank_acc.get("Right", 100) < 60.0:
            weaknesses.append(
                f"Right-flank progression breakdown ({flank_acc.get('Right', 0)}% pass completion on the right wing)."
            )
            recommendations.append(
                "Rotate central midfield support (CM8/CDM6) toward the right half-space to relieve right-flank pressure."
            )

        # Movement & compactness evaluation
        compactness = movement.get("team_compactness_m", 0)
        if 0 < compactness <= 24.0:
            strengths.append(
                f"Cohesive team shape (compactness spread {compactness}m) supporting quick counter-pressing."
            )
        elif compactness > 24.0:
            weaknesses.append(
                f"Stretched vertical/horizontal spacing ({compactness}m spread) leaving exploitable gaps between lines."
            )
            recommendations.append(
                "Compress distance between defensive and midfield lines during defensive transitions."
            )

        if len(movement.get("high_intensity_runners", [])) >= 4:
            strengths.append(
                f"High off-ball pressing work rate led by {', '.join(movement['high_intensity_runners'][:4])}."
            )

        # Shooting efficiency
        if shooting.get("shot_conversion_pct", 0) >= 25.0:
            strengths.append(
                f"Clinical final-third finishing ({shooting['goals']} goals from {shooting['total_shots']} shots)."
            )

        if not recommendations:
            recommendations.append("Maintain current progressive overload patterns while varying switch-of-play tempo.")

        return {
            "strengths": strengths,
            "weaknesses": weaknesses,
            "recommendations": recommendations,
        }

    def run_full_analysis(
        self, events_df: pd.DataFrame, tracking_df: pd.DataFrame
    ) -> Dict[str, Any]:
        passing = self.compute_passing_metrics(events_df)
        movement = self.compute_movement_metrics(tracking_df)
        shooting = self.compute_shooting_metrics(events_df)
        tactical_profile = self.evaluate_tactical_profile(passing, movement, shooting)
        return {
            "passing_metrics": passing,
            "movement_metrics": movement,
            "shooting_metrics": shooting,
            "tactical_profile": tactical_profile,
        }
