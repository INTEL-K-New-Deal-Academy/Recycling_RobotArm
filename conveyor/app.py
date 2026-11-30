import threading, time
from flask import Flask, jsonify, request
from gpiozero import OutputDevice

app = Flask(__name__)
relay = OutputDevice(17, active_high=True, initial_value=False)
lock = threading.Lock()
state = {"mode": "off", "speed": 50}   # off / on / pulse
PERIOD = 2.0  # 한 주기(초). 릴레이 보호용이라 줄이지 마셔유

def pulse_loop():
    while True:
        with lock:
            pulsing = state["mode"] == "pulse"
            on_t = PERIOD * state["speed"] / 100
            if pulsing:
                relay.on()
        if not pulsing:
            time.sleep(0.1)
            continue
        time.sleep(on_t)
        with lock:
            if state["mode"] == "pulse":
                relay.off()
        time.sleep(PERIOD - on_t)

threading.Thread(target=pulse_loop, daemon=True).start()

PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>컨베이어 제어</title>
<style>
body{font-family:sans-serif;text-align:center;padding:30px;background:#f4f4f4}
#st{font-size:26px;margin:16px}
button{font-size:22px;padding:16px 28px;margin:8px;border:none;border-radius:12px;color:#fff}
.on{background:#2e9e5b}.off{background:#d9443a}.pl{background:#3b6fd6}
input{width:80%;max-width:400px}
</style></head><body>
<h1>컨베이어 벨트</h1>
<div id="st">상태 확인 중...</div>
<button class="on" onclick="setMode('on')">계속 돌리기</button>
<button class="off" onclick="setMode('off')">끄기</button>
<h3>느리게 돌리기: <span id="spv">50</span>%</h3>
<input id="sp" type="range" min="10" max="90" step="10" value="50"
 oninput="spv.textContent=this.value" onchange="if(cur=='pulse')setMode('pulse')">
<br><button class="pl" onclick="setMode('pulse')">느리게 돌리기</button>
<script>
let cur='off';
async function setMode(m){
 const r=await fetch('/set',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({mode:m,speed:+sp.value})});show(await r.json());}
async function load(){const r=await fetch('/status');show(await r.json());}
function show(d){cur=d.mode;
 st.textContent=d.mode=='on'?'계속 도는 중':d.mode=='pulse'?'느리게 도는 중 ('+d.speed+'%)':'멈춤';}
load();setInterval(load,2000);
</script></body></html>"""

@app.route("/")
def index():
    return PAGE

@app.route("/set", methods=["POST"])
def set_mode():
    data = request.get_json()
    mode = data.get("mode", "off")
    speed = max(10, min(90, int(data.get("speed", 50))))
    with lock:
        state["mode"] = mode
        state["speed"] = speed
        if mode == "on":
            relay.on()
        elif mode == "off":
            relay.off()
    return jsonify(state)

@app.route("/status")
def status():
    return jsonify(state)

if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000)
    finally:
        relay.off()