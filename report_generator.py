"""Downloadable HTML (print-to-PDF) and CSV Valuation & Model Summary Report builder."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import pandas as pd


def build_html_valuation_report(
    active_model_name: str,
    leaderboard_df: pd.DataFrame,
    history_records: List[Dict[str, Any]],
    dataset_stats: Dict[str, Any],
) -> str:
    """Generate a styled, print-ready HTML report summarizing models and valuations."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lb_html = leaderboard_df.to_html(index=False, classes="styled-table", border=0)

    if history_records:
        hist_df = pd.DataFrame(history_records)
        hist_html = hist_df.to_html(index=False, classes="styled-table", border=0)
    else:
        hist_html = "<p>No valuations logged in this session yet.</p>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>PropVal AI — Valuation & ML Summary Report</title>
<style>
  body {{ font-family: 'Segoe UI', Inter, Arial, sans-serif; color: #0F172A; background: #F8FAFC; margin: 0; padding: 36px; }}
  .container {{ max-width: 1020px; margin: 0 auto; background: #FFFFFF; padding: 36px; border-radius: 16px; border: 1px solid #E2E8F0; box-shadow: 0 10px 30px rgba(15,23,42,0.06); }}
  .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #E2E8F0; padding-bottom: 18px; margin-bottom: 24px; }}
  .badge {{ background: #EEF2FF; color: #4F46E5; padding: 6px 14px; border-radius: 999px; font-weight: 600; font-size: 13px; }}
  h1 {{ margin: 0; font-size: 26px; color: #0F172A; }}
  h2 {{ margin-top: 28px; font-size: 18px; color: #1E293B; border-left: 4px solid #4F46E5; padding-left: 10px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0; }}
  .kpi {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: 14px; }}
  .kpi-label {{ font-size: 12px; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; color: #0F172A; margin-top: 4px; }}
  .styled-table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  .styled-table th {{ background: #0F172A; color: #FFFFFF; text-align: left; padding: 10px 12px; }}
  .styled-table td {{ padding: 9px 12px; border-bottom: 1px solid #E2E8F0; }}
  .styled-table tr:nth-child(even) {{ background: #F8FAFC; }}
  .footer {{ margin-top: 32px; font-size: 12px; color: #64748B; text-align: center; border-top: 1px solid #E2E8F0; padding-top: 14px; }}
  @media print {{ body {{ background: #fff; padding: 0; }} .container {{ box-shadow: none; border: none; }} }}
</style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>PropVal AI — Real Estate Valuation & ML Report</h1>
        <p style="color:#64748B; margin:4px 0 0 0;">Generated on {timestamp} | Active Production Model: <strong>{active_model_name}</strong></p>
      </div>
      <span class="badge">Executive Summary</span>
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Dataset Records</div><div class="kpi-val">{dataset_stats.get('records', 'N/A')}</div></div>
      <div class="kpi"><div class="kpi-label">Active Features</div><div class="kpi-val">{dataset_stats.get('features', 'N/A')}</div></div>
      <div class="kpi"><div class="kpi-label">Best Model R²</div><div class="kpi-val">{dataset_stats.get('best_r2', 'N/A')}</div></div>
      <div class="kpi"><div class="kpi-label">Mean Price</div><div class="kpi-val">{dataset_stats.get('mean_price', 'N/A')}</div></div>
    </div>

    <h2>1. Model Benchmark Leaderboard</h2>
    {lb_html}

    <h2>2. Logged Property Valuations</h2>
    {hist_html}

    <div class="footer">
      PropVal AI — Intelligent Real Estate Price Prediction & Machine Learning Workbench | Open in browser and press Ctrl+P to export as PDF.
    </div>
  </div>
</body>
</html>
"""
