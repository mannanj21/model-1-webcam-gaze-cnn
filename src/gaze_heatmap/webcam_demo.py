"""Local browser UI and FastAPI adapter for Model 1 webcam capture."""

from __future__ import annotations

from pathlib import Path

from .webcam import WebcamSessionStore

try:  # Keep the module importable when the optional web dependency is absent.
    from pydantic import BaseModel
except ImportError:  # pragma: no cover - exercised only without the API extra
    BaseModel = object


class StartRequest(BaseModel):
    participant_id: str
    screen_width: int
    screen_height: int


class CalibrationRequest(BaseModel):
    session_id: str
    target: str | None = None
    features: list[float] | None = None


class SampleRequest(BaseModel):
    session_id: str
    recording_id: str
    timestamp_ms: int
    features: list[float] | None = None
    valid: bool


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Model 1 — Webcam screen gaze</title>
<style>
:root{font-family:system-ui,sans-serif;color:#17223b;background:#f2f5fb}body{max-width:1000px;margin:0 auto;padding:2rem}h1{margin-bottom:.2rem}.notice{border-left:5px solid #a21caf;background:#fff;padding:1rem;border-radius:.4rem}.grid{display:grid;grid-template-columns:300px 1fr;gap:1.5rem;margin-top:1.5rem}video{width:100%;background:#111;border-radius:.5rem}.panel{background:#fff;padding:1rem;border-radius:.6rem;box-shadow:0 1px 4px #0002}button{background:#155eef;border:0;border-radius:.4rem;color:#fff;padding:.7rem 1rem;font-weight:600;font-size:1rem}button:disabled{opacity:.5}input{font:inherit;padding:.5rem;width:15rem}.stimulus{height:420px;background:linear-gradient(#d9efff 0 67%,#a9d48b 67%);border-radius:.6rem;position:relative;overflow:hidden;color:#17223b}.dot{position:absolute;width:42px;height:42px;border-radius:50%;background:#fbbf24;box-shadow:0 0 24px #fbbf24}.scene-face{position:absolute;width:150px;height:180px;border-radius:48% 48% 42% 42%;background:#efbf94;border:5px solid #784d3b;top:105px}.eye{position:absolute;top:67px;width:26px;height:18px;border-radius:50%;background:white;border:2px solid #423027}.pupil{position:absolute;top:4px;width:10px;height:10px;background:#1f2937;border-radius:50%}.nose{position:absolute;top:103px;left:68px;width:12px;height:10px;border-radius:50%;background:#bf7d69}.mouth{position:absolute;top:126px;left:48px;width:50px;height:17px;border-bottom:3px solid #7c4540;border-radius:50%}.animal{position:absolute;top:205px;width:115px;height:80px;border-radius:45% 55% 40% 40%;background:#b37c52;border:4px solid #633f2b}.animal:before,.animal:after{content:'';position:absolute;top:-34px;width:45px;height:48px;background:#b37c52;border:4px solid #633f2b}.animal:before{left:8px;border-radius:85% 5% 70% 5%;transform:rotate(-18deg)}.animal:after{right:8px;border-radius:5% 85% 5% 70%;transform:rotate(18deg)}.ball{position:absolute;width:64px;height:64px;border-radius:50%;background:#f4c542;border:5px solid #c2742a;box-shadow:inset -12px -8px #e65d46}.arrow{position:absolute;top:175px;font-size:72px;color:#155eef;font-weight:800}.label{position:absolute;left:1rem;bottom:1rem;background:#ffffffdb;padding:.5rem;border-radius:.35rem}.maps{display:flex;flex-wrap:wrap;gap:8px}.map canvas{width:96px;height:96px;border:1px solid #abb}.map{font-size:.75rem;width:100px}pre{white-space:pre-wrap;overflow:auto;background:#111827;color:#e5e7eb;padding:1rem;border-radius:.4rem}</style></head>
<body><h1>Model 1: webcam screen-gaze CNN</h1><p class="notice"><strong>Experimental research output only.</strong> Webcam gaze is estimated after calibration and is not Tobii eye-tracker data. A result is not a clinical diagnosis, screening decision, autism probability, or severity score. Camera frames remain in this browser; only derived numeric features are sent to this local service.</p>
<div class="grid"><section class="panel"><label>Local participant ID<br><input id="participant" value="webcam_demo" pattern="[A-Za-z0-9_-]+"></label><p><button id="start">Start local session</button></p><video id="camera" muted playsinline></video><p id="state">Camera has not started.</p></section><section class="panel"><div id="stimulus" class="stimulus"><div id="dot" class="dot" hidden></div><div id="label" class="label">Start a session to begin.</div></div></section></div>
<section class="panel"><h2>Result</h2><pre id="result">Awaiting capture.</pre><div id="maps" class="maps"></div></section>
<script type="module">
const state=document.querySelector('#state'), out=document.querySelector('#result'), video=document.querySelector('#camera'), dot=document.querySelector('#dot'), label=document.querySelector('#label'), start=document.querySelector('#start');
let session=null, landmarker=null, active=false;
const targetOrder=['top_left','top_center','top_right','middle_left','center','middle_right','bottom_left','bottom_center','bottom_right'];
const targetPosition={top_left:[8,8],top_center:[50,8],top_right:[92,8],middle_left:[8,50],center:[50,50],middle_right:[92,50],bottom_left:[8,92],bottom_center:[50,92],bottom_right:[92,92]};
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function api(path,body){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const data=await r.json();if(!r.ok)throw new Error(data.detail||JSON.stringify(data));return data}
function average(points,indices){let x=0,y=0;for(const i of indices){if(!points[i])return null;x+=points[i].x;y+=points[i].y}return [x/indices.length,y/indices.length]}
function features(){if(!landmarker||video.readyState<2)return null;const result=landmarker.detectForVideo(video,performance.now());const p=result.faceLandmarks?.[0];if(!p)return null;const li=average(p,[468,469,470,471,472]),ri=average(p,[473,474,475,476,477]),le1=p[33],le2=p[133],re1=p[362],re2=p[263],nose=p[1];if(!li||!ri||!le1||!le2||!re1||!re2||!nose)return null;const lx=(li[0]-le1.x)/(le2.x-le1.x),ly=(li[1]-le1.y)/(le2.y-le1.y),rx=(ri[0]-re1.x)/(re2.x-re1.x),ry=(ri[1]-re1.y)/(re2.y-re1.y);const v=[lx,ly,rx,ry,nose.x,nose.y];return v.every(Number.isFinite)?v:null}
function showTarget(name,text){const [x,y]=targetPosition[name]||[50,50];dot.hidden=false;dot.style.left=`calc(${x}% - 21px)`;dot.style.top=`calc(${y}% - 21px)`;label.textContent=text}
function renderStimulus(index){const host=document.querySelector('#stimulus');host.querySelectorAll('.scene-item').forEach(node=>node.remove());const right=index%2===0,animalRight=index%3!==0;const make=(klass,left,top)=>{const node=document.createElement('div');node.className='scene-item '+klass;node.style.left=left;node.style.top=top;host.append(node);return node};const face=make('scene-face',right?'calc(100% - 190px)':'40px','105px');for(const side of [48,94]){const eye=document.createElement('div');eye.className='eye';eye.style.left=side+'px';const pupil=document.createElement('div');pupil.className='pupil';pupil.style.left=(right?13:3)+'px';eye.append(pupil);face.append(eye)}face.append(Object.assign(document.createElement('div'),{className:'nose'}),Object.assign(document.createElement('div'),{className:'mouth'}));make('animal',animalRight?'calc(100% - 165px)':'50px','205px');make('ball',animalRight?'80px':'calc(100% - 145px)','245px');const arrow=make('arrow',right?'calc(100% - 290px)':'210px','145px');arrow.textContent=right?'→':'←';label.textContent=`Social-attention proxy ${index+1} of 18. Observe the person, animal, and shared object naturally.`}
async function loadLandmarker(){const vision=await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14');const fileset=await vision.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');landmarker=await vision.FaceLandmarker.createFromOptions(fileset,{baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task'},runningMode:'VIDEO',numFaces:1,outputFaceBlendshapes:false});}
async function observeTarget(name){let sent=0;const until=Date.now()+1800;while(Date.now()<until){const f=features();if(f){await api('/webcam/calibration/observe',{session_id:session.session_id,target:name,features:f});sent++}await wait(100)}if(sent<8)throw new Error(`Calibration target ${name} had too few reliable face/iris observations. Improve lighting and face the camera.`)}
async function captureRecording(recordingId,index){renderStimulus(index);dot.hidden=true;const end=Date.now()+5000;while(Date.now()<end){const f=features();await api('/webcam/recording/sample',{session_id:session.session_id,recording_id:recordingId,timestamp_ms:Date.now()-session.started_at_ms,features:f,valid:!!f});await wait(100)}}
function renderMaps(items){const host=document.querySelector('#maps');host.replaceChildren();for(const item of items){const card=document.createElement('div');card.className='map';card.textContent=`${item.recording_id}: ${item.valid_samples}/${item.attempted_samples}`;if(item.map){const c=document.createElement('canvas');c.width=c.height=64;const ctx=c.getContext('2d'),image=ctx.createImageData(64,64),peak=Math.max(...item.map.flat());for(let y=0;y<64;y++)for(let x=0;x<64;x++){const q=peak?item.map[y][x]/peak:0,i=4*(y*64+x);image.data[i]=255*q;image.data[i+1]=100*(1-q);image.data[i+2]=255*(1-q);image.data[i+3]=255}ctx.putImageData(image,0,0);card.append(document.createElement('br'),c)}host.append(card)}}
start.onclick=async()=>{try{start.disabled=true;state.textContent='Requesting local camera access…';const id=document.querySelector('#participant').value;const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false});video.srcObject=stream;await video.play();state.textContent='Loading local landmark model…';await loadLandmarker();session=await api('/webcam/session/start',{participant_id:id,screen_width:screen.width,screen_height:screen.height});session.started_at_ms=Date.now();for(const target of targetOrder){showTarget(target,`Calibration: look at the yellow dot (${target.replace('_',' ')}).`);await wait(500);await observeTarget(target)}dot.hidden=true;state.textContent='Checking calibration…';const calibration=await api('/webcam/calibration/complete',{session_id:session.session_id});if(!calibration.accepted)throw new Error(`Held-out calibration error is too high (${calibration.held_out_normalized_rmse.toFixed(3)}). Improve lighting/position and retry.`);for(let i=0;i<session.recordings.length;i++)await captureRecording(session.recordings[i],i);dot.hidden=true;label.textContent='Generating maps and checking coverage…';const result=await api('/webcam/session/complete',{session_id:session.session_id});out.textContent=JSON.stringify({status:result.status,child_score:result.child_score,reason:result.reason,usable_recordings:result.usable_recordings,attempted_recordings:result.attempted_recordings,calibration_error:result.calibration.held_out_normalized_rmse,calibration_quality:result.calibration_quality,warning:result.warning,disclaimer:result.disclaimer},null,2);renderMaps(result.maps);state.textContent=result.status==='ok'?'Completed. Files were saved only locally.':'Capture saved, but no score was produced because quality coverage was insufficient.'}catch(error){out.textContent='Capture stopped: '+error.message;state.textContent='No score produced. Correct the issue and start a new session.'}finally{active=false;start.disabled=false}};
</script></body></html>"""


FULLSCREEN_CAPTURE_OVERLAY = r"""
<style>
#stimulus:fullscreen{width:100vw;height:100vh;border-radius:0}
#stimulus:fullscreen .scene-face{transform:scale(1.75);transform-origin:top left}
#stimulus:fullscreen .animal,#stimulus:fullscreen .ball,#stimulus:fullscreen .arrow{transform:scale(1.65);transform-origin:top left}
#stimulus:fullscreen .label{font-size:1.25rem;left:2rem;bottom:2rem}
</style>
<script>
(() => {
  const startButton = document.querySelector('#start');
  const stimulus = document.querySelector('#stimulus');
  const camera = document.querySelector('#camera');
  const result = document.querySelector('#result');
  const dot = document.querySelector('#dot');
  const label = document.querySelector('#label');
  let captureActive = false;
  function finishCapture() {
    if (!captureActive) return;
    captureActive = false;
    const stream = camera.srcObject;
    if (stream && stream.getTracks) stream.getTracks().forEach(track => track.stop());
    camera.pause();
    camera.srcObject = null;
    if (document.fullscreenElement === stimulus && document.exitFullscreen) document.exitFullscreen().catch(() => {});
  }
  // Capture phase runs before the existing module's click handler, retaining
  // the browser user gesture required by the Fullscreen API.
  startButton.addEventListener('click', () => {
    // A completed or failed run must not leave a stale stream/result in the
    // browser when the participant starts again.
    const staleStream = camera.srcObject;
    if (staleStream && staleStream.getTracks) staleStream.getTracks().forEach(track => track.stop());
    camera.pause();
    camera.srcObject = null;
    stimulus.querySelectorAll('.scene-item').forEach(node => node.remove());
    dot.hidden = true;
    label.textContent = 'Starting a new session. Preparing calibration.';
    captureActive = true;
    result.textContent = 'Starting a new local capture session.';
    if (document.fullscreenElement !== stimulus && stimulus.requestFullscreen) stimulus.requestFullscreen().catch(() => {});
  }, true);
  new MutationObserver(() => {
    const text = result.textContent || '';
    if (text.startsWith('Capture stopped:') || text.includes('"status"')) setTimeout(finishCapture, 0);
  }).observe(result, {childList: true, characterData: true, subtree: true});
})();
</script>
"""


def create_webcam_app(checkpoint_path: str | Path, output_root: str | Path):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("webcam app requires: pip install -e '.[api,cnn]'") from exc

    store = WebcamSessionStore(output_root, checkpoint_path)
    app = FastAPI(title="Model 1 webcam screen-gaze CNN", version="0.1.0")

    def guarded(callback):
        try:
            return callback()
        except (TypeError, ValueError, FileExistsError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return PAGE.replace("</body>", FULLSCREEN_CAPTURE_OVERLAY + "</body>")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "clinical_use": False, "raw_video_persisted": False}

    @app.post("/webcam/session/start")
    def start(request: StartRequest) -> dict:
        return guarded(lambda: store.start(request.participant_id, request.screen_width, request.screen_height))

    @app.post("/webcam/calibration/observe")
    def observe(request: CalibrationRequest) -> dict:
        return guarded(lambda: store.observe_calibration(request.session_id, request.target or "", request.features or []))

    @app.post("/webcam/calibration/complete")
    def calibrate(request: CalibrationRequest) -> dict:
        return guarded(lambda: store.complete_calibration(request.session_id))

    @app.post("/webcam/recording/sample")
    def sample(request: SampleRequest) -> dict:
        return guarded(lambda: store.add_sample(request.session_id, request.recording_id, request.timestamp_ms, request.features, request.valid))

    @app.post("/webcam/session/complete")
    def complete(request: CalibrationRequest) -> dict:
        return guarded(lambda: store.complete(request.session_id))

    return app
