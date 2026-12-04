import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.analytics.tactical_engine import TacticalAnalyzerEngine
from app.ai.insight_generator import TacticalAIInsightGenerator


def test_full_sample_analysis():
    engine = TacticalAnalyzerEngine()
    match_info, events_df = engine.load_events_from_json("data/sample_match_events.json")
    tracking_df = engine.load_tracking_from_csv("data/sample_tracking.csv")

    results = engine.run_full_analysis(events_df, tracking_df)

    assert results["passing_metrics"]["total_passes"] > 0
    assert 0 <= results["passing_metrics"]["pass_accuracy_pct"] <= 100
    assert results["movement_metrics"]["avg_team_speed_mps"] > 0
    assert results["shooting_metrics"]["goals"] == 2
    assert len(results["tactical_profile"]["strengths"]) >= 1

    ai_gen = TacticalAIInsightGenerator()
    report = ai_gen.generate_tactical_brief(match_info, results)
    assert "Tactical Match Report" in report
