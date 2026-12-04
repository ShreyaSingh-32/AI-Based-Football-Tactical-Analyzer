import os
import json
from typing import Dict, Any
import requests


class TacticalAIInsightGenerator:
    """Generates coach-ready tactical reports from computed match metrics.
    Supports external LLM endpoints (e.g., IBM watsonx.ai) with a reliable
    deterministic fallback when offline or unconfigured.
    """

    def __init__(self):
        self.api_url = os.getenv("AI_API_URL", "").strip()
        self.api_key = os.getenv("AI_API_KEY", "").strip()
        self.model_id = os.getenv("AI_MODEL_ID", "ibm/granite-13b-instruct-v2").strip()

    def generate_tactical_brief(
        self, match_info: Dict[str, Any], analysis: Dict[str, Any]
    ) -> str:
        if self.api_url and self.api_key:
            try:
                return self._call_llm_api(match_info, analysis)
            except Exception as exc:
                fallback = self._build_deterministic_brief(match_info, analysis)
                return f"{fallback}\n\n*(Note: External LLM endpoint unavailable [{exc}]; served deterministic tactical analysis.)*"

        return self._build_deterministic_brief(match_info, analysis)

    def _call_llm_api(self, match_info: Dict[str, Any], analysis: Dict[str, Any]) -> str:
        prompt = (
            "You are an elite football tactical analyst. Summarize the match metrics into "
            "Executive Summary, Tactical Strengths, Tactical Weaknesses, and Half-Time Adjustments:\n"
            f"Match: {json.dumps(match_info)}\n"
            f"Metrics: {json.dumps(analysis['tactical_profile'])}"
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model_id": self.model_id,
            "input": prompt,
            "parameters": {"max_new_tokens": 350, "temperature": 0.3},
        }
        resp = requests.post(self.api_url, headers=headers, json=payload, timeout=12)
        resp.raise_for_status()
        data = resp.json()
        if "results" in data and data["results"]:
            return data["results"][0].get("generated_text", "").strip()
        return data.get("text", self._build_deterministic_brief(match_info, analysis))

    @staticmethod
    def _build_deterministic_brief(
        match_info: Dict[str, Any], analysis: Dict[str, Any]
    ) -> str:
        home = match_info.get("home_team", "Home Team")
        away = match_info.get("away_team", "Away Team")
        formation = match_info.get("formation_home", "4-3-3")
        passing = analysis["passing_metrics"]
        movement = analysis["movement_metrics"]
        shooting = analysis["shooting_metrics"]
        profile = analysis["tactical_profile"]

        lines = [
            f"### Tactical Match Report: {home} ({formation}) vs {away}",
            f"- **Possession & Progression:** {passing['completed_passes']}/{passing['total_passes']} passes completed "
            f"({passing['pass_accuracy_pct']}%), generating {passing['progressive_passes']} progressive passes and "
            f"{shooting['goals']} goals from {shooting['total_shots']} shots.",
            f"- **Spatial Shape & Tempo:** Team compactness index at **{movement['team_compactness_m']}m** with a "
            f"defensive line height of **{movement['defensive_line_height_m']}m** and mean outfield speed of "
            f"**{movement['avg_team_speed_mps']} m/s**.",
            "",
            "#### Identified Tactical Strengths",
        ]
        for s in profile["strengths"]:
            lines.append(f"- {s}")

        lines.append("\n#### Identified Tactical Weaknesses")
        if profile["weaknesses"]:
            for w in profile["weaknesses"]:
                lines.append(f"- {w}")
        else:
            lines.append("- No critical structural weaknesses detected in sampled window.")

        lines.append("\n#### Actionable Coaching Adjustments")
        for r in profile["recommendations"]:
            lines.append(f"- {r}")

        return "\n".join(lines)
