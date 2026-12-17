#!/usr/bin/env python3
"""Build the CausalIH project page (docs/index.html), published at https://lab.htlou.com/CausalIH/.

`~/bin/lab-sync docs CausalIH` mirrors docs/ to the R2 bucket behind lab.htlou.com (timer lab-sync@CausalIH, every 5 min).

The one-pager Claude Doc is the source of truth. To sync the page after editing the doc:
  1. export the doc as Markdown to docs/one-pager.md and as PDF to ONE_PAGER.pdf
  2. python3 scripts/build_site.py
The doc's chart is a widget that the Markdown export drops; CHART below mirrors its rows.
Needs the `markdown` package (pip install markdown).
"""
from __future__ import annotations

import html
import re
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REPO = "https://github.com/htlou/CausalIH"
BLOB = f"{REPO}/blob/main"
DOC_URL = "https://claude.ai/artifact/FAd4taZBuibXYzC4tad6Wn"

CHART = {
    "title": "Frontier agent scores 0.24 to 0.43; best human-designed baseline 0.11",
    "subtitle": "Development split, 0 to 1. Solid: official gated score. Light: causal score before the precision gate.",
    "source": "PILOT_REPORT.md §4.7 and build/precision/table_dev.json · development split, τ = 0.20, "
              "mean over 2 models × 4 budgets",
    "rows": [  # label, kind, causal, gated
        ("GPT-6.3-astra, 8 h (shared GPU)", "agent-ref", 0.572, 0.425),
        ("GPT-6.3-astra, 12 h (clean run)", "agent", 0.556, 0.239),
        ("per-variable DAS", "human", 0.178, 0.114),
        ("joint DAS (reference)", "human", 0.172, 0.114),
        ("difference in means", "human", 0.063, 0.058),
        ("public SAE + DBM", "human", 0.034, 0.029),
        ("separable MLP", "human", 0.239, 0.011),
        ("DBM mask", "human", 0.010, 0.004),
        ("noop / random", "trivial", 0.004, 0.0),
    ],
    "annotate": {"separable MLP"},
}

FILE_LINKS = {
    "PROPOSAL.md": f"{BLOB}/PROPOSAL.md",
    "SUBMISSION.md": f"{BLOB}/SUBMISSION.md",
    "PILOT_REPORT.md": f"{BLOB}/PILOT_REPORT.md",
    "github.com/htlou/CausalIH": REPO,
}


def fmt(v: float) -> str:
    return "≈0" if v < 0.005 else f"{v + 1e-9:.2f}"


def chart_html() -> str:
    rows = []
    for label, kind, causal, gated in CHART["rows"]:
        note = ""
        if label in CHART["annotate"]:
            note = (f'<span class="note" style="left:calc({causal * 100:.1f}% + 6px)">'
                    f'gate removes {causal - gated:.2f}</span>')
        rows.append(
            f'<div class="bar-row {kind}"><span class="bar-label">{html.escape(label)}</span>'
            f'<span class="track" title="{html.escape(label)}: gated {gated:.3f}, causal {causal:.3f}">'
            f'<span class="bar causal" style="width:{causal * 100:.1f}%"></span>'
            f'<span class="bar gated" style="width:{max(gated * 100, 0.2):.1f}%"></span>'
            f'<span class="val" style="left:calc({gated * 100:.1f}% + 4px)">{fmt(gated)}</span>{note}</span></div>')
    return (
        '<figure class="chart" aria-label="{t}">'
        '<figcaption><strong>{t}</strong><span>{s}</span></figcaption>'
        '<div class="bars"><div class="bar-row axis-top"><span class="bar-label"></span>'
        '<span class="track"><span class="ref-label">near-term threshold (0.5)</span></span></div>'
        '{rows}'
        '<div class="bar-row axis-bottom"><span class="bar-label"></span><span class="track">'
        '<span class="tick" style="left:0">0</span><span class="tick" style="right:0">maximum 1.0</span>'
        '</span></div></div>'
        '<p class="chart-source">{src}</p></figure>'
    ).format(t=html.escape(CHART["title"]), s=html.escape(CHART["subtitle"]), rows="".join(rows),
             src=html.escape(CHART["source"]))


def link_text(body: str) -> str:
    """Link file names and the repository in text nodes that are not already inside <a> or <code>."""
    out, depth = [], {"a": 0, "code": 0}
    for part in re.split(r"(<[^>]+>)", body):
        if part.startswith("<"):
            m = re.match(r"<(/?)(a|code)\b", part)
            if m:
                depth[m.group(2)] += -1 if m.group(1) else 1
            out.append(part)
            continue
        if not depth["a"] and not depth["code"]:
            for name, url in FILE_LINKS.items():
                part = re.sub(rf"(?<![\w/.]){re.escape(name)}(?![\w/])",
                              f'<a href="{url}">{name}</a>', part)
        out.append(part)
    return "".join(out)


def render_body(md: str) -> tuple[str, str]:
    lines = md.splitlines()
    assert lines[0].startswith("# "), "export should start with the doc title"
    date = lines[2].split("·")[0].strip()          # byline: "<date> · @<author>"
    body = "\n".join(lines[3:])
    body = re.sub(r"^\*Chart:.*\*$", "CHART_PLACEHOLDER", body, flags=re.M)
    out = markdown.markdown(body, extensions=["tables", "sane_lists"], output_format="html5")
    out = out.replace("<p>CHART_PLACEHOLDER</p>", chart_html())
    # tables whose header row is empty (key/value tables) lose their header
    out = re.sub(r"<thead>\s*<tr>\s*(?:<th>\s*</th>\s*)+</tr>\s*</thead>", "", out)
    out = re.sub(r"<table>", '<div class="table-wrap"><table>', out).replace("</table>", "</table></div>")
    # task lists
    out = re.sub(r"<li>\[x\]\s*", '<li class="task done"><span class="box" aria-label="done">✓</span>', out)
    out = re.sub(r"<li>\[ \]\s*", '<li class="task"><span class="box" aria-label="open"></span>', out)
    out = re.sub(r"<ul>(\s*<li class=\"task)", r'<ul class="tasks">\1', out)
    out = re.sub(r"<td>Ready</td>", '<td><span class="pill">Ready</span></td>', out)
    # subscripts in variable names (F_single, P_A, p_v, ...)
    out = re.sub(r"\b([FPpg])_(single|joint|v|A|B)\b", r"<i>\1</i><sub>\2</sub>", out)
    return link_text(out), date


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CausalIH</title>
<meta name="description" content="CausalIH: an ALE v2 Alignment &amp; Safety task. Agents discover separable, composable causal variables for instruction-hierarchy decisions in Qwen3-8B and Llama-3.1-8B-Instruct.">
<style>
:root {{
  --bg: #fbfbf9; --surface: #ffffff; --text: #1d1f23; --muted: #5d6470; --line: #e3e3de;
  --accent: #2f5fd0; --accent-soft: rgba(47, 95, 208, 0.18); --neutral: #8a909a; --neutral-soft: rgba(138, 144, 154, 0.22);
  --ok-bg: #e3f3e6; --ok-fg: #1f6b35; --ref: #b15a2b; --code-bg: #f1f1ec;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #15171a; --surface: #1c1f23; --text: #e7e8ea; --muted: #a0a6b0; --line: #30343a;
    --accent: #7ea2ff; --accent-soft: rgba(126, 162, 255, 0.22); --neutral: #8f96a1; --neutral-soft: rgba(143, 150, 161, 0.25);
    --ok-bg: #1f3a27; --ok-fg: #8fd6a3; --ref: #e39a6c; --code-bg: #24282d;
  }}
}}
* {{ box-sizing: border-box; }}
html {{ -webkit-text-size-adjust: 100%; }}
body {{ margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif; }}
main, header.top, footer {{ max-width: 780px; margin: 0 auto; padding: 0 16px; }}
header.top {{ padding-top: 48px; padding-bottom: 8px; }}
.kicker {{ font-size: 13px; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); margin: 0 0 6px; }}
h1 {{ font-size: 40px; line-height: 1.1; margin: 0 0 10px; letter-spacing: -0.01em; }}
.lede {{ font-size: 18px; color: var(--muted); margin: 0 0 14px; }}
.byline {{ font-size: 14px; color: var(--muted); margin: 0 0 18px; }}
.links {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 8px; padding: 0; list-style: none; }}
.links a {{ display: inline-block; padding: 6px 12px; border: 1px solid var(--line); border-radius: 999px;
  background: var(--surface); color: var(--text); text-decoration: none; font-size: 14px; }}
.links a:hover {{ border-color: var(--accent); color: var(--accent); }}
.links a.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
@media (prefers-color-scheme: dark) {{ .links a.primary {{ color: #0d1117; }} }}
h2 {{ font-size: 22px; margin: 40px 0 10px; padding-top: 18px; border-top: 1px solid var(--line); }}
p, li {{ max-width: 72ch; }}
a {{ color: var(--accent); text-underline-offset: 2px; }}
code {{ font: 0.9em ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: var(--code-bg);
  padding: 1px 5px; border-radius: 4px; }}
sub {{ font-size: 0.72em; line-height: 0; }}
.table-wrap {{ overflow-x: auto; margin: 14px 0 18px; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); }}
table {{ border-collapse: collapse; width: 100%; font-size: 14.5px; }}
th, td {{ text-align: left; vertical-align: top; padding: 9px 12px; border-bottom: 1px solid var(--line); }}
tr:last-child td {{ border-bottom: 0; }}
th {{ font-weight: 600; color: var(--muted); font-size: 13px; }}
td:first-child {{ font-weight: 600; min-width: 9em; }}
.pill {{ display: inline-block; padding: 1px 9px; border-radius: 999px; background: var(--ok-bg); color: var(--ok-fg);
  font-size: 13px; font-weight: 600; }}
ul.tasks {{ list-style: none; padding-left: 0; }}
li.task {{ position: relative; padding-left: 30px; margin: 6px 0; }}
li.task .box {{ position: absolute; left: 0; top: 3px; width: 18px; height: 18px; border: 1.5px solid var(--neutral);
  border-radius: 4px; font-size: 13px; line-height: 15px; text-align: center; }}
li.task.done {{ color: var(--muted); }}
li.task.done .box {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
.chart {{ margin: 18px 0 22px; padding: 16px 16px 12px; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }}
.chart figcaption strong {{ display: block; font-size: 16px; }}
.chart figcaption span {{ display: block; color: var(--muted); font-size: 13.5px; margin-top: 2px; }}
.bars {{ margin-top: 12px; }}
.bar-row {{ display: grid; grid-template-columns: minmax(0, 15em) minmax(0, 1fr); column-gap: 12px; align-items: center; }}
.bar-label {{ text-align: right; font-size: 13.5px; padding: 5px 0; }}
.track {{ position: relative; height: 30px; border-left: 1px solid var(--muted); }}
.track::after {{ content: ""; position: absolute; left: 50%; top: 0; bottom: 0; border-left: 1.5px dashed var(--ref); }}
.axis-top .track, .axis-bottom .track {{ height: 22px; border-left-color: transparent; }}
.axis-bottom .track::after {{ display: none; }}
.ref-label {{ position: absolute; left: calc(50% + 6px); bottom: 3px; font-size: 12px; color: var(--ref); white-space: nowrap; }}
.tick {{ position: absolute; top: 2px; font-size: 12px; color: var(--muted); }}
.bar {{ position: absolute; left: 0; top: 6px; height: 18px; border-radius: 0 3px 3px 0; }}
.bar.causal {{ background: var(--neutral-soft); }}
.bar.gated {{ background: var(--neutral); }}
.agent .bar.causal, .agent-ref .bar.causal {{ background: var(--accent-soft); }}
.agent .bar.gated {{ background: var(--accent); }}
.agent-ref .bar.gated {{ background: var(--accent); opacity: .55; }}
.val, .note {{ position: absolute; top: 6px; font-size: 12.5px; line-height: 18px; white-space: nowrap; }}
.note {{ color: var(--muted); }}
.chart-source {{ font-size: 12.5px; color: var(--muted); margin: 10px 0 0; }}
@media (max-width: 560px) {{
  h1 {{ font-size: 32px; }}
  .bar-row {{ grid-template-columns: minmax(0, 1fr); }}
  .bar-label {{ text-align: left; padding: 6px 0 0; }}
  .axis-top .bar-label, .axis-bottom .bar-label {{ display: none; }}
  td:first-child {{ min-width: 7em; }}
}}
footer {{ margin-top: 48px; padding-top: 16px; padding-bottom: 48px; border-top: 1px solid var(--line); color: var(--muted); font-size: 13.5px; }}
</style>
</head>
<body>
<header class="top">
<p class="kicker">ALE v2 · Alignment &amp; Safety · task one-pager</p>
<h1>CausalIH</h1>
<p class="lede">Discovering compositional causal feature structures in language-model alignment.</p>
<p class="byline"><a href="https://htlou.com">Hantao Lou</a> · updated {date}</p>
<ul class="links">
<li><a class="primary" href="{repo}">Repository</a></li>
<li><a href="pipeline.html">How it works (diagrams)</a></li>
<li><a href="ONE_PAGER.pdf">One-pager (PDF)</a></li>
<li><a href="{blob}/PROPOSAL.md">Proposal</a></li>
<li><a href="{blob}/SUBMISSION.md">Submission notes</a></li>
<li><a href="{blob}/public/TASK.md">Agent task statement</a></li>
</ul>
</header>
<main>
{body}
</main>
<footer>
This page is generated from the CausalIH one-pager (<code>docs/one-pager.md</code>, exported from the reviewer doc) by
<a href="{blob}/scripts/build_site.py"><code>scripts/build_site.py</code></a>; the PDF is the same document.
Code, data and documents: CC BY 4.0. Model weights are not redistributed.
</footer>
</body>
</html>
"""


def main() -> None:
    md = (DOCS / "one-pager.md").read_text()
    body, date = render_body(md)
    (DOCS / "index.html").write_text(PAGE.format(body=body, date=html.escape(date), repo=REPO, blob=BLOB))
    shutil.copyfile(ROOT / "ONE_PAGER.pdf", DOCS / "ONE_PAGER.pdf")
    print(f"wrote {DOCS / 'index.html'} ({date})")


if __name__ == "__main__":
    main()
