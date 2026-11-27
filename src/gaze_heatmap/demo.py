"""Minimal local browser demo for schema-valid classifier recordings."""

from __future__ import annotations

from pathlib import Path

from .api import create_app


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Gaze heat-map demo</title>
<style>body{font-family:system-ui;max-width:900px;margin:3rem auto;line-height:1.45}textarea{width:100%;height:20rem;font-family:ui-monospace}button{padding:.6rem 1rem}pre{background:#f4f4f4;padding:1rem;white-space:pre-wrap}.maps{display:flex;flex-wrap:wrap;gap:1rem}.map{width:150px;font-size:.8rem}.map canvas{width:128px;height:128px;image-rendering:pixelated;border:1px solid #bbb}</style>
</head><body><h1>Gaze heat-map research demo</h1>
<p>This is an experimental benchmark interface, not a clinical tool. Submit schema-valid participant-linked gaze samples as JSON.</p>
<p>Use a complete one-child JSON payload with at least 20 valid samples per usable recording. Export a compatible local payload with <code>gaze-heatmap export-participant</code>, then paste its content below.</p>
<textarea id="payload">{"records": []}</textarea>
<p><button onclick="predict()">Run prediction</button></p><pre id="result">Awaiting input.</pre><div id="maps" class="maps"></div>
<script>
function renderMaps(recordings){const host=document.getElementById('maps');host.replaceChildren();for(const item of recordings){const card=document.createElement('div');card.className='map';card.textContent=`${item.experiment_id} · ${item.valid_samples}/${item.attempted_samples}`;if(item.map){const canvas=document.createElement('canvas');canvas.width=64;canvas.height=64;const ctx=canvas.getContext('2d');const pixels=ctx.createImageData(64,64);const peak=Math.max(...item.map.flat());for(let y=0;y<64;y++)for(let x=0;x<64;x++){const value=peak?item.map[y][x]/peak:0;const i=4*(y*64+x);pixels.data[i]=Math.round(255*value);pixels.data[i+1]=Math.round(110*(1-value));pixels.data[i+2]=Math.round(255*(1-value));pixels.data[i+3]=255}ctx.putImageData(pixels,0,0);card.append(document.createElement('br'),canvas)}else{card.append(document.createElement('br'),document.createTextNode('Unavailable: insufficient valid gaze'))}host.append(card)}}
async function predict(){const out=document.getElementById('result');try{const data=JSON.parse(document.getElementById('payload').value);const response=await fetch('/classifier/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const result=await response.json();out.textContent=JSON.stringify(result,null,2);if(response.ok){const maps=await fetch('/classifier/preview-maps',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});renderMaps((await maps.json()).recordings||[])}}catch(error){out.textContent='Input error: '+error.message}}
</script></body></html>"""


def create_demo_app(model_path: str | Path, model_type: str = "baseline"):
    """Create a research-only UI coupled to an explicit classifier model bundle."""
    try:
        from fastapi.responses import HTMLResponse
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("demo support requires: pip install -e '.[api]'") from exc
    app = create_app(model_path, model_type)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return PAGE

    return app
