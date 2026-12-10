"""
dashboard.py
============
Live anomaly dashboard for the MetroPT-3 air compressor.

    MQTT broker --> subscriber --> AnomalyDetector (preprocessing + autoencoder)
                                        |
                                        v
                         tiny web server  -->  http://127.0.0.1:8000

Only the Python standard library + paho-mqtt are needed (the page draws its own
charts, no CDN). The right-hand panel of the page is a chat box wired to
`chat_reply()` below: replace that function to plug in a chatbot.

Run from a terminal:
    python dashboard.py --topic metropt3/demo/sensors --publish --csv "MetroPT3(AirCompressor).csv"
or start it from the Live_Dashboard notebook.
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from .detector import AnomalyDetector
    from .chatbot import answer_from_state
except ImportError:
    from detector import AnomalyDetector
    from chatbot import answer_from_state

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# CHATBOT HOOK  -- replace the body of this function to connect a chatbot.
#   message : the text the user typed in the chat panel
#   context : dict with the current dashboard state, e.g.
#             context["stats"], context["latest"], context["anomalies"],
#             context["config"]["threshold"]
#   returns : the reply text shown in the chat panel
# --------------------------------------------------------------------------
def chat_reply(message, context):
    return answer_from_state(message, context)


class DashboardState:
    """Thread-safe store for everything the web page shows."""

    def __init__(self, detector, topic="", history=600, azure_results=False):
        self.detector = detector
        self.topic = topic
        self.azure_results = azure_results
        self.lock = threading.Lock()
        self.points = collections.deque(maxlen=history)
        self.anomalies = collections.deque(maxlen=15)
        self.recent_results = collections.deque(maxlen=30)
        self.latest = None
        self.last_message_time = None
        self.stats = {
            "received": 0, "scored": 0, "anomalies": 0,
            "warmup": 0, "invalid": 0, "ended": False, "connected": False,
        }

    def ingest(self, rec):
        """Called for every raw sensor message that arrives from MQTT."""
        self.last_message_time = time.time()
        if rec.get("event") == "end":
            with self.lock:
                self.stats["ended"] = True
            return
        out = self.detector.score(rec)
        if out["status"] == "ok":
            print(
                "MQTT DEBUG:",
                out["timestamp"],
                "| Error:", out["error"],
                "| Anomaly:", out["is_anomaly"]
            )
        with self.lock:
            s = self.stats
            s["received"] += 1
            if out["status"] == "ok":
                s["scored"] += 1
                s["anomalies"] += int(out["is_anomaly"])
                self.latest = {
                    "timestamp": out["timestamp"],
                    "error": out["error"],
                    "is_anomaly": out["is_anomaly"],
                    "top_features": out["top_features"],
                    "sensors": {k: rec.get(k) for k in self.detector.sensors},
                }
                if out["is_anomaly"]:
                    top = out["top_features"][0][0] if out["top_features"] else ""
                    self.anomalies.appendleft(
                        {"t": out["timestamp"], "error": out["error"], "top_feature": top}
                    )
            elif out["status"] == "warmup":
                s["warmup"] += 1
            else:
                s["invalid"] += 1
                return
            sensors = self.detector.sensors
            self.points.append({
                "t": out["timestamp"],
                "e": out["error"],
                "a": None if out["is_anomaly"] is None else int(out["is_anomaly"]),
                "v": [rec.get(k) for k in sensors],
            })

    def ingest_azure_result(self, result):
        """Store a result already scored by the deployed Azure pipeline."""
        now = time.time()
        status = result.get("status", "unknown")
        timestamp = result.get("timestamp") or datetime.fromtimestamp(now).isoformat(timespec="seconds")
        anomaly = result.get("is_anomaly")
        error = result.get("error")
        threshold = result.get("threshold", self.detector.threshold)
        raw_features = result.get("top_features") or []
        features = [
            (item.get("feature", ""), item.get("contribution", 0.0))
            if isinstance(item, dict) else (item[0], item[1])
            for item in raw_features
        ]
        top_feature = features[0][0] if features else ""

        with self.lock:
            stats = self.stats
            stats["received"] += 1
            self.last_message_time = now
            if status == "ok" and anomaly is not None:
                stats["scored"] += 1
                stats["anomalies"] += int(bool(anomaly))
                self.latest = {
                    "timestamp": timestamp,
                    "error": error,
                    "threshold": threshold,
                    "is_anomaly": bool(anomaly),
                    "top_features": features,
                    "sensors": {},
                }
                if anomaly:
                    self.anomalies.appendleft({
                        "t": timestamp, "error": error, "top_feature": top_feature,
                    })
            elif status == "warmup" or not result.get("ready", True):
                stats["warmup"] += 1
            else:
                stats["invalid"] += 1

            self.recent_results.appendleft({
                "timestamp": timestamp,
                "status": "ANOMALY" if anomaly else ("Normal" if status == "ok" else status),
                "is_anomaly": anomaly,
                "error": error,
                "threshold": threshold,
                "top_feature": top_feature,
            })
            self.points.append({
                "t": timestamp,
                "e": error,
                "a": None if anomaly is None else int(bool(anomaly)),
                "v": [None] * len(self.detector.sensors),
            })

    def snapshot(self):
        with self.lock:
            return {
                "config": {
                    "threshold": self.detector.threshold,
                    "sensors": self.detector.sensors,
                    "window": self.detector.window,
                    "topic": self.topic,
                    "azure_results": self.azure_results,
                },
                "stats": {
                    **self.stats,
                    "last_message_time": self.last_message_time,
                },
                "latest": self.latest,
                "anomalies": list(self.anomalies),
                "recent_results": list(self.recent_results),
                "points": list(self.points),
            }


class DashboardServer(ThreadingHTTPServer):
    # On Windows, allow_reuse_address=True lets TWO servers share one port, and the
    # browser can then hit an old dead one and load forever. Keep it off.
    allow_reuse_address = False
    daemon_threads = True


def make_handler(state, chat_handler):
    page = (HERE / "dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the console quiet
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/api/state":
                body = json.dumps(state.snapshot()).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/chat":
                self._send(404, b"not found", "text/plain")
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                message = str(json.loads(self.rfile.read(size))["message"])
                snap = state.snapshot()
                snap.pop("points", None)  # keep the chatbot context small
                reply = chat_handler(message, snap)
            except Exception as exc:  # never crash the server because of the chatbot
                reply = f"Chat error: {exc}"
            self._send(200, json.dumps({"reply": reply}).encode(), "application/json")

    return Handler


def _make_mqtt_client():
    import paho.mqtt.client as mqtt

    if hasattr(mqtt, "CallbackAPIVersion"):  # paho-mqtt >= 2.0
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    return mqtt.Client()  # paho-mqtt 1.x


def _consume_azure_results(state, namespace, hub, from_latest=False):
    """Read scored results from Event Hubs and update the dashboard state."""
    try:
        from azure.eventhub import EventHubConsumerClient
        from azure.identity import DefaultAzureCredential

        with EventHubConsumerClient(
            fully_qualified_namespace=namespace,
            eventhub_name=hub,
            consumer_group="$Default",
            credential=DefaultAzureCredential(),
        ) as consumer:
            state.stats["connected"] = True
            position = "@latest" if from_latest else "-1"
            print(f"Azure results: reading {hub} (position {position})")

            def on_event(partition_context, event):
                if event is None:
                    return
                try:
                    result = json.loads(event.body_as_str(encoding="UTF-8"))
                    if isinstance(result, dict):
                        state.ingest_azure_result(result)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    print("Skipping an unreadable Event Hub result:", exc)

            consumer.receive(on_event=on_event, starting_position=position)
    except Exception as exc:
        state.stats["connected"] = False
        state.stats["azure_error"] = str(exc)
        print("Azure Event Hub reader stopped:", exc)


def start(
    topic,
    broker_host="broker.hivemq.com",
    broker_port=1883,
    artifacts_dir="artifacts",
    web_port=8000,
    history=600,
    chat_handler=chat_reply,
    azure_results=False,
    event_hub_namespace="",
    event_hub_name="scored-results",
    from_latest=False,
):
    """Start MQTT subscriber + web server in background threads. Returns a handle."""
    detector = AnomalyDetector(artifacts_dir)
    state = DashboardState(detector, topic=topic, history=history, azure_results=azure_results)

    # Use the first free port starting at web_port (so an old dashboard never blocks a new one)
    server = None
    for port in range(web_port, web_port + 20):
        try:
            server = DashboardServer(("127.0.0.1", port), make_handler(state, chat_handler))
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError(f"No free port between {web_port} and {web_port + 19}.")
    web_port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # Self-check: the page must answer before we hand the link to the user
    url = f"http://127.0.0.1:{web_port}"
    try:
        urllib.request.urlopen(url + "/api/state", timeout=5).read()
    except Exception as exc:
        server.shutdown()
        raise RuntimeError(f"The dashboard server started but does not answer at {url}: {exc}")

    if azure_results:
        if not event_hub_namespace:
            server.shutdown()
            raise RuntimeError("Set EVENT_HUB_NAMESPACE or pass --event-hub-namespace.")
        reader = threading.Thread(
            target=_consume_azure_results,
            args=(state, event_hub_namespace, event_hub_name, from_latest),
            daemon=True,
        )
        reader.start()
        return {"state": state, "server": server, "client": None,
                "azure_reader": reader, "url": url}

    client = _make_mqtt_client()
    subscribed = threading.Event()

    def on_connect(c, userdata, flags, rc, *extra):
        failed = rc.is_failure if hasattr(rc, "is_failure") else rc != 0
        if failed:
            print("MQTT connection failed:", rc)
            return
        c.subscribe(topic, qos=1)  # subscribe here so reconnects re-subscribe
        state.stats["connected"] = True
        subscribed.set()

    def on_message(c, userdata, msg):
        try:
            state.ingest(json.loads(msg.payload))
        except ValueError:
            pass

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(broker_host, broker_port, keepalive=60)
    client.loop_start()
    if not subscribed.wait(15):
        raise RuntimeError("Could not connect to the MQTT broker (check internet / broker host).")

    return {"state": state, "server": server, "client": client, "url": url}


def stop(handle):
    if handle.get("client") is not None:
        handle["client"].loop_stop()
        handle["client"].disconnect()
    handle["server"].shutdown()


def start_publisher(topic, csv, host, port, start_from, rows, delay):
    cmd = [
        sys.executable, str(HERE / "sensor_publisher.py"),
        "--csv", csv, "--host", host, "--port", str(port), "--topic", topic,
        "--start", start_from, "--rows", str(rows), "--delay", str(delay),
    ]
    log = open("publisher.log", "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="metropt3/demo/sensors")
    ap.add_argument("--host", default="broker.hivemq.com")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--web-port", type=int, default=8000)
    ap.add_argument("--publish", action="store_true", help="also start the simulated sensors")
    ap.add_argument("--csv", default="MetroPT3(AirCompressor).csv")
    ap.add_argument("--start", default="2020-04-17 18:00:00")
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--delay", type=float, default=0.02)
    ap.add_argument("--azure-results", action="store_true",
                    help="Show scored results from Azure Event Hubs instead of local MQTT")
    ap.add_argument("--event-hub-namespace", default="",
                    help="Event Hubs namespace FQDN; defaults to EVENT_HUB_NAMESPACE")
    ap.add_argument("--event-hub", default="scored-results",
                    help="Event Hub containing scored results")
    ap.add_argument("--from-latest", action="store_true",
                    help="In Azure mode, wait for new results instead of loading retained results")
    a = ap.parse_args()

    namespace = a.event_hub_namespace or os.getenv("EVENT_HUB_NAMESPACE", "")
    topic = f"Azure Event Hubs / {a.event_hub}" if a.azure_results else a.topic
    handle = start(
        topic, a.host, a.port, a.artifacts, a.web_port,
        azure_results=a.azure_results,
        event_hub_namespace=namespace,
        event_hub_name=a.event_hub,
        from_latest=a.from_latest,
    )
    print("Dashboard:", handle["url"])
    webbrowser.open(handle["url"])
    pub = start_publisher(a.topic, a.csv, a.host, a.port, a.start, a.rows, a.delay) if a.publish and not a.azure_results else None
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        if pub and pub.poll() is None:
            pub.terminate()
        stop(handle)


if __name__ == "__main__":
    main()
