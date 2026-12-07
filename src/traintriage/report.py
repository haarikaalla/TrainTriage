from __future__ import annotations

import json
from html import escape


def render_html(result: dict) -> str:
    findings = result["findings"]
    cards = "".join(
        f'<article class="card"><span class="badge {escape(f["severity"])}">{escape(f["severity"].upper())}</span>'
        f'<h3>{escape(f["title"])}</h3><p>{escape(f["evidence"])}</p>'
        f'<p><strong>Next step:</strong> {escape(f["action"])}</p><small>{escape(f["code"])}</small></article>'
        for f in findings
    ) or '<p class="empty">No findings from the checks run. This does not prove the evaluation is leakage-free.</p>'
    evaluation = result["evaluation"]
    if evaluation["status"] == "ok":
        score_rows = "".join(
            f'<tr><td>{escape(key.replace("_", " ").title())}</td><td>{value["roc_auc"]:.4f}</td><td>{value["accuracy"]:.4f}</td><td>{value["test_rows"]}</td></tr>'
            for key, value in evaluation.items() if isinstance(value, dict) and "roc_auc" in value
        )
        eval_html = f'<table><thead><tr><th>Diagnostic baseline</th><th>ROC AUC</th><th>Accuracy</th><th>Test rows</th></tr></thead><tbody>{score_rows}</tbody></table><p class="muted">{escape(evaluation["note"])}</p>'
    else:
        eval_html = f'<p>{escape(evaluation.get("reason", "Score comparison was disabled."))}</p>'
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TrainTriage audit</title><style>
    :root{{font-family:Inter,ui-sans-serif,system-ui,sans-serif;color:#e8edf4;background:#0b1020}}body{{margin:0}}main{{max-width:980px;margin:auto;padding:48px 24px 80px}}h1{{font-size:44px;margin:8px 0}}h2{{margin-top:44px}}p{{line-height:1.6}}.eyebrow{{color:#6ee7b7;text-transform:uppercase;letter-spacing:.16em;font-weight:700}}.intro,.muted,small{{color:#9ba9bd}}.stats{{display:flex;gap:12px;flex-wrap:wrap;margin:28px 0}}.stat,.card{{background:#151d30;border:1px solid #2c3850;border-radius:14px;padding:20px}}.stat{{min-width:150px}}.stat b{{display:block;font-size:28px}}.card{{margin:12px 0}}.card h3{{margin:12px 0 4px}}.badge{{font-size:11px;font-weight:800;letter-spacing:.1em;color:#0b1020;background:#fbbf24;padding:5px 9px;border-radius:99px}}.badge.high{{background:#fb7185}}.badge.medium{{background:#fbbf24}}.badge.review{{background:#93c5fd}}table{{width:100%;border-collapse:collapse;background:#151d30;border-radius:12px;overflow:hidden}}td,th{{text-align:left;padding:14px;border-bottom:1px solid #2c3850}}.empty{{padding:20px;border:1px solid #2c3850;border-radius:12px}}footer{{margin-top:50px;color:#9ba9bd}}
    </style></head><body><main><div class="eyebrow">TrainTriage / audit report</div><h1>Can you trust this score?</h1><p class="intro">Evidence-first checks for tabular ML evaluation.</p><div class="stats"><div class="stat"><b>{result["rows"]}</b>rows</div><div class="stat"><b>{result["features_checked"]}</b>features checked</div><div class="stat"><b>{len(findings)}</b>findings</div></div><h2>Findings</h2>{cards}<h2>Score comparison</h2>{eval_html}<footer>{''.join(f'<p>• {escape(x)}</p>' for x in result["limitations"])}</footer></main></body></html>'''


def render_json(result: dict) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False) + "\n"
