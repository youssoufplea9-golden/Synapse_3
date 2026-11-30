import base64
from html import escape
from pathlib import Path

from backend.app.models import Analysis

DISCLAIMER = ("SYNAPSE 2.0 is an academic research prototype. It is not clinically validated, is not a medical device, "
              "and must not be used for diagnosis or treatment decisions.")


def _img(path: Path, alt: str) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img alt="{escape(alt)}" src="data:image/png;base64,{b64}"><figcaption>{escape(alt)}</figcaption></figure>'


def build_report(a: Analysis, adir: Path, models: list[dict]) -> str:
    c, s = a.classification, a.segmentation
    rows = ""
    if c:
        rows += f"<h2>Classification</h2><p><b>{escape(c['label'])}</b> &mdash; confidence {c['confidence']:.1%}</p><table>"
        rows += "".join(f"<tr><td>{escape(k)}</td><td>{v:.1%}</td></tr>" for k, v in sorted(c["probabilities"].items(), key=lambda kv: -kv[1]))
        rows += "</table>"
    if s:
        rows += "<h2>Segmentation</h2><table>"
        rows += f"<tr><td>Model</td><td>{escape(str(s.get('model_name') or '-'))}</td></tr>"
        modality = escape(str(s.get("modality_trained_on") or "-"))
        modalities = s.get("modalities") or []
        if modalities:
            modality += f" ({escape(', '.join(str(item) for item in modalities))})"
        rows += f"<tr><td>Trained on</td><td>{modality}</td></tr>"
        if s.get("in_channels") is not None:
            rows += f"<tr><td>Input channels</td><td>{int(s['in_channels'])}</td></tr>"
        rows += f"<tr><td>Tumour detected</td><td>{'yes' if s['tumor_detected'] else 'no'}</td></tr>"
        rows += f"<tr><td>Slices with tumour</td><td>{s['tumor_slices']} of {s['num_slices']}</td></tr>"
        rows += f"<tr><td>Peak slice area (share of brain slice)</td><td>{s['peak_area_fraction_of_brain_slice']:.2%}</td></tr>"
        rows += f"<tr><td>Tumour share of brain volume (model space)</td><td>{s['tumor_fraction_of_brain_volume']:.2%}</td></tr></table>"
    warn = "".join(f"<li>{escape(w)}</li>" for w in a.warnings)
    mrows = "".join(f"<tr><td>{escape(m['task'])}</td><td>{escape(m.get('name') or '-')}</td><td>{(m.get('sha256') or '-')[:12]}</td></tr>" for m in models if m["available"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>SYNAPSE 2.0 report {a.id[:8]}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem;color:#0b1b33}}
h1{{margin-bottom:0}}table{{border-collapse:collapse;margin:.5rem 0}}td{{border-bottom:1px solid #dbe4f0;padding:.3rem 1rem .3rem 0}}
figure{{display:inline-block;margin:0 1rem 1rem 0}}img{{max-width:380px;border-radius:6px}}.d{{background:#fff4e5;padding:.8rem 1rem;border-radius:6px}}</style></head><body>
<h1>SYNAPSE 2.0 analysis report</h1><p>Analysis {a.id} &middot; {a.created_at:%Y-%m-%d %H:%M} UTC &middot; {escape(a.filename)} ({escape(a.file_format)})</p>
<div>{_img(adir / 'preview.png', 'Analysed slice')}{_img(adir / 'overlay.png', 'Segmentation overlay')}</div>
{rows}{'<h2>Notes</h2><ul>' + warn + '</ul>' if warn else ''}
<h2>Models</h2><table>{mrows}</table><p class="d">{DISCLAIMER}</p></body></html>"""
