import threading
import time

import webview

PAGE = """<!doctype html><title>Probe</title><body style="font:20px -apple-system;background:Canvas;color:CanvasText">
<h1>Window works</h1><canvas id=c width=300 height=100></canvas><p id=p></p><script>
const gl = document.getElementById('c').getContext('webgl2'); if (gl) { gl.clearColor(1, 0.3, 0.4, 1); gl.clear(gl.COLOR_BUFFER_BIT); }
document.getElementById('p').textContent = 'webgl2: ' + !!gl + ' GestureEvent: ' + ('GestureEvent' in window) + ' dpr: ' + devicePixelRatio + ' ' + navigator.userAgent;
</script>"""


def report():
    time.sleep(8)
    print("page says:", window.evaluate_js("document.getElementById('p').textContent"), flush=True)
    print("size:", window.width, window.height, flush=True)


window = webview.create_window("Probe", html=PAGE, width=900, height=600)
threading.Thread(target=report, daemon=True).start()
webview.start()
