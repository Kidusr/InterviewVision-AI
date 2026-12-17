"""Writes session reports as JSON, for other systems, and as a standalone HTML page."""

import html
import json
import os
from datetime import datetime
from typing import Any, Dict

from .behavior_engine import SessionMetrics

REPORT_VERSION = "2.1.0"


def _describe_offset(yaw: float, pitch: float) -> str:
    """Describe the camera position relative to the candidate's screen.

    Positive yaw is towards image-right, which is the candidate's left in an unmirrored image.
    """
    parts = []
    if abs(yaw) >= 3:
        parts.append(f"{abs(yaw):.0f}\u00b0 to the candidate's {'left' if yaw > 0 else 'right'}")
    if abs(pitch) >= 3:
        parts.append(f"{abs(pitch):.0f}\u00b0 {'above' if pitch > 0 else 'below'}")
    return " and ".join(parts) if parts else "centred on the screen"


class InterviewReporter:
    """Writes JSON and HTML reports for a finished session."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _path(self, session_id: str, ext: str) -> str:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id) or "session"
        return os.path.join(self.output_dir, f"report_{safe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}")

    def build_report_data(self, metrics: SessionMetrics, candidate_id: str, session_id: str) -> Dict[str, Any]:
        cal = metrics.calibration
        t0 = metrics.session_start_timestamp
        return {
            "metadata": {
                "system": "InterviewVision AI",
                "version": REPORT_VERSION,
                "generated_at": datetime.now().isoformat(),
                "candidate_id": candidate_id,
                "session_id": session_id,
                "disclaimer": (
                    "This report describes observable behaviour detected in the video. "
                    "It does not make hiring decisions or assess competence."
                ),
            },
            "summary_metrics": {
                "duration_seconds": round(metrics.total_duration_seconds, 2),
                "total_frames": metrics.total_frames_processed,
                "evaluated_frames": metrics.evaluated_frames,
                "presence_percentage": round(metrics.candidate_presence_percentage, 1),
                "screen_focus_percentage": round(metrics.screen_focus_percentage, 1),
                "posture_upright_percentage": round(metrics.posture_upright_percentage, 1),
                "average_attention_score": round(metrics.average_attention_score, 1),
                "integrity_risk_level": metrics.integrity_risk_level,
                "risk_score": metrics.risk_score,
            },
            "risk_breakdown": metrics.risk_breakdown,
            "alert_counts": metrics.alert_counts,
            "environment_scan": [{"object": e.label, "count": e.count, "note": e.note} for e in metrics.environment],
            "identity_verification": metrics.identity,
            "system_health": metrics.system_health,
            "camera_setup": {
                "calibrated": cal.calibrated,
                "model": cal.model,
                "camera_offset_from_screen_deg": {
                    "horizontal": round(cal.camera_offset_yaw_deg, 1),
                    "vertical": round(cal.camera_offset_pitch_deg, 1),
                },
                "calibration_distance_cm": round(cal.calibration_distance_cm, 1),
                "average_distance_cm": round(metrics.average_distance_cm, 1),
                "calibration_events": [
                    {"time_offset_sec": round(max(0.0, e.timestamp - t0), 2), "reason": e.reason} for e in cal.events
                ],
            },
            "integrity_events_summary": {
                "phone_detected_duration_seconds": round(metrics.phone_detection_duration_seconds, 2),
                "multiple_people_duration_seconds": round(metrics.multiple_people_duration_seconds, 2),
                "absence_duration_seconds": round(metrics.candidate_absence_duration_seconds, 2),
                "prolonged_looking_away_incidents": metrics.prolonged_looking_away_count,
                "total_alerts_count": len(metrics.alerts),
            },
            "timeline_alerts": [
                {
                    "alert_type": a.alert_type,
                    "severity": a.severity,
                    "start_time_offset_sec": round(max(0.0, a.start_timestamp - t0), 2),
                    "duration_seconds": round(a.duration_seconds, 2),
                    "description": a.description,
                }
                for a in metrics.alerts
            ],
        }

    def generate_json_report(
        self, metrics: SessionMetrics, candidate_id: str = "CANDIDATE-001", session_id: str = "SESSION-001"
    ) -> str:
        """Write the JSON report and return its path."""
        path = self._path(session_id, "json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.build_report_data(metrics, candidate_id, session_id), f, indent=2, ensure_ascii=False)
        return path

    def generate_html_report(
        self, metrics: SessionMetrics, candidate_id: str = "CANDIDATE-001", session_id: str = "SESSION-001"
    ) -> str:
        """Write the HTML report and return its path."""
        esc = html.escape
        risk_color = {"LOW": "#10b981", "MODERATE": "#f59e0b", "HIGH": "#ef4444"}.get(
            metrics.integrity_risk_level, "#6b7280"
        )
        t0 = metrics.session_start_timestamp

        if not metrics.alerts:
            rows_html = "<tr><td colspan='4' class='empty'>No events were recorded.</td></tr>"
        else:
            rows = []
            for a in metrics.alerts:
                cls = "crit" if a.severity == "CRITICAL" else "warn"
                rows.append(
                    f"<tr><td>+{max(0.0, a.start_timestamp - t0):.1f}s</td>"
                    f"<td><span class='sev {cls}'>{esc(a.severity)}</span></td>"
                    f"<td class='type'>{esc(a.alert_type)}</td>"
                    f"<td class='muted'>{esc(a.description)} ({a.duration_seconds:.1f}s)</td></tr>"
                )
            rows_html = "\n".join(rows)

        if metrics.risk_breakdown:
            risk_rows = "".join(
                f"<tr><td class='type'>{esc(k)}</td><td>{metrics.alert_counts.get(k, 0)}</td><td>{v:.0f}</td></tr>"
                for k, v in metrics.risk_breakdown.items()
            )
            risk_html = (
                f"<table><thead><tr><th>Event type</th><th>Occurrences</th><th>Risk points</th></tr></thead>"
                f"<tbody>{risk_rows}</tbody></table>"
            )
        else:
            risk_html = "<p class='muted'>No integrity events contributed to the risk score.</p>"
        if metrics.environment:
            env_items = "".join(
                f"<li>{esc(e.label)} &times; {e.count} <span class='muted'>({esc(e.note)})</span></li>"
                for e in metrics.environment
            )
            env_html = (
                f"<ul>{env_items}</ul><p class='muted'>Items present and static at the start are treated "
                f"as part of the room. They raise alerts only if moved or handled during the interview.</p>"
            )
        else:
            env_html = "<p class='muted'>No notable objects in the room at session start.</p>"

        hl = metrics.system_health or {}
        health_html = ""
        if hl.get("detector_error_frames"):
            health_html = (
                f"<div class='disclaimer' style='background:#fee2e2;border-color:#ef4444;color:#991b1b'>"
                f"<strong>Monitoring degraded:</strong> object detection failed on "
                f"{hl['detector_error_frames']} frames ({esc(str(hl.get('last_error', '')))}). "
                f"Objects may have been missed during those frames.</div>"
            )
        ident = metrics.identity or {}
        if not ident.get("enabled"):
            id_html = "<p class='muted'>Identity verification was disabled.</p>"
        elif not ident.get("enrolled"):
            id_html = "<p class='muted'>Candidate's face was never clear enough to enrol.</p>"
        else:
            parts = [
                f"Candidate enrolled from {ident.get('gallery_views', 0)} views; "
                f"{ident.get('checks', 0)} periodic checks"
            ]
            if ident.get("checks"):
                parts.append(
                    f", median similarity {ident.get('median_similarity', 0):.2f} "
                    f"(same person &ge; {ident.get('match_threshold', 0):.2f})"
                )
            mism = ident.get("mismatch_checks", 0)
            parts.append(
                f". <strong>{mism} check(s) indicated a different person.</strong>"
                if mism
                else ". The same person was present throughout."
            )
            idc = ident.get("id_check")
            if idc:
                parts.append(f"<br>ID document check: {esc(idc)}")
            id_html = f"<div class='setup'>{''.join(parts)}</div>"

        cal = metrics.calibration
        if cal.calibrated:
            setup = (
                f"Camera is {_describe_offset(cal.camera_offset_yaw_deg, cal.camera_offset_pitch_deg)} "
                f"relative to where the candidate looks at their screen; calibrated at "
                f"~{cal.calibration_distance_cm:.0f} cm "
                f"({'geometric screen model' if cal.model == 'geometric' else 'angular baseline'})."
            )
        else:
            setup = "Calibration did not complete (candidate's face was not visible long enough)."
        recals = [e for e in cal.events if e.reason != "initial calibration"]
        recal_html = ""
        if recals:
            items = "".join(f"<li>+{max(0.0, e.timestamp - t0):.1f}s: {esc(e.reason)}</li>" for e in recals)
            recal_html = f"<ul class='muted'>{items}</ul>"

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>InterviewVision AI report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #f8fafc; color: #1e293b; margin: 0; padding: 32px; }}
        .container {{ max-width: 900px; margin: 0 auto; background: #ffffff; border-radius: 12px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); padding: 32px; }}
        .header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; border-bottom: 2px solid #e2e8f0; padding-bottom: 20px; }}
        .badge-risk {{ background: {risk_color}; color: white; padding: 6px 14px; border-radius: 20px; font-weight: 700; font-size: 14px; white-space: nowrap; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 16px; margin: 24px 0; }}
        .card {{ background: #f1f5f9; padding: 18px; border-radius: 8px; text-align: center; }}
        .card-num {{ font-size: 28px; font-weight: 800; color: #0f172a; margin-top: 6px; font-variant-numeric: tabular-nums; }}
        .card-label {{ font-size: 13px; font-weight: 600; color: #64748b; text-transform: uppercase; }}
        h3 {{ margin-top: 32px; font-size: 18px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 16px; }}
        th {{ background: #f8fafc; text-align: left; padding: 12px; font-size: 13px; color: #475569; border-bottom: 2px solid #cbd5e1; }}
        td {{ padding: 12px; border-bottom: 1px solid #e5e7eb; }}
        td.type {{ font-weight: 500; }}
        td.empty {{ text-align: center; padding: 18px; color: #6b7280; }}
        .muted {{ color: #4b5563; }}
        .sev {{ padding: 4px 8px; border-radius: 4px; font-weight: 600; font-size: 12px; }}
        .sev.crit {{ background: #fee2e2; color: #991b1b; }}
        .sev.warn {{ background: #fef3c7; color: #92400e; }}
        .setup {{ background: #eff6ff; border-left: 4px solid #3b82f6; padding: 14px 16px; border-radius: 4px; font-size: 14px; }}
        .disclaimer {{ margin-top: 32px; padding: 16px; background: #fffbeb; border-left: 4px solid #f59e0b; font-size: 13px; color: #92400e; border-radius: 4px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div>
                <h1 style="margin: 0; font-size: 24px;">InterviewVision AI Report</h1>
                <p style="margin: 4px 0 0 0; color: #64748b; font-size: 14px;">Session: {esc(session_id)} | Candidate: {esc(candidate_id)} | Duration: {metrics.total_duration_seconds:.0f}s</p>
            </div>
            <div><span class="badge-risk">RISK: {esc(metrics.integrity_risk_level)} ({metrics.risk_score:.0f} pts)</span></div>
        </div>

        <div class="grid">
            <div class="card"><div class="card-label">Attention Score</div><div class="card-num">{metrics.average_attention_score:.1f}%</div></div>
            <div class="card"><div class="card-label">Screen Focus</div><div class="card-num">{metrics.screen_focus_percentage:.1f}%</div></div>
            <div class="card"><div class="card-label">Presence</div><div class="card-num">{metrics.candidate_presence_percentage:.1f}%</div></div>
            <div class="card"><div class="card-label">Posture Upright</div><div class="card-num">{metrics.posture_upright_percentage:.1f}%</div></div>
        </div>

        {health_html}
        <h3>Risk Score Breakdown</h3>
        {risk_html}

        <h3>Identity Verification</h3>
        {id_html}

        <h3>Room Scan (environment baseline)</h3>
        {env_html}

        <h3>Camera Setup (auto-calibrated)</h3>
        <div class="setup">{esc(setup)}{f" Average distance: {metrics.average_distance_cm:.0f} cm." if metrics.average_distance_cm else ""}{recal_html}</div>

        <h3>Observed Integrity Events</h3>
        <table>
            <thead><tr><th>Time</th><th>Severity</th><th>Event Type</th><th>Details</th></tr></thead>
            <tbody>
{rows_html}
            </tbody>
        </table>

        <div class="disclaimer">
            <strong>Note:</strong> This report is based only on the video: presence, face identity, head pose, eye gaze, posture, feed integrity and detected objects. Gaze is judged relative to the candidate's calibrated screen position, not the camera. Events have innocent explanations as well as suspicious ones; the report is meant to support a human reviewer, not to make decisions.
        </div>
    </div>
</body>
</html>
"""
        path = self._path(session_id, "html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html_content)
        return path
