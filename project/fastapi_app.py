
import json
from pathlib import Path
from contextlib import asynccontextmanager

import paho.mqtt.client as mqtt
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    from .dashboard import DashboardState
    from .detector import AnomalyDetector
    from .chatbot import answer_from_state
except ImportError:
    from dashboard import DashboardState
    from detector import AnomalyDetector
    from chatbot import answer_from_state



BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DASHBOARD_FILE = BASE_DIR / "dashboard.html"

MQTT_HOST = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "metropt3/demo/sensors"



detector = AnomalyDetector(ARTIFACTS_DIR)

state = DashboardState(
    detector=detector,
    topic=MQTT_TOPIC
)



class ChatRequest(BaseModel):
    message: str



def handle_mqtt_message(client, userdata, msg):
    try:
        raw = msg.payload.decode("utf-8")
        record = json.loads(raw)

        if not isinstance(record, dict):
            print("MQTT INVALID: Message is not a JSON object")
            return

        if record.get("event") == "end":
            print("Sensor simulation finished.")
            return

        # Temporary diagnostic logging
        print("MQTT RECEIVED KEYS:", list(record.keys()))

        # Process the reading only once
        state.ingest(record)

    except Exception as e:
        print(f"MQTT message error: {e}")



@asynccontextmanager
async def lifespan(app: FastAPI):

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2
    )

    app.state.mqtt_connected = False
    app.state.mqtt_client = None

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            client.subscribe(MQTT_TOPIC, qos=1)

            app.state.mqtt_connected = True

            with state.lock:
                state.stats["connected"] = True

            print(f"Connected to MQTT topic: {MQTT_TOPIC}")

        else:
            print(f"MQTT connection failed: {reason_code}")

    def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
        app.state.mqtt_connected = False

        with state.lock:
            state.stats["connected"] = False

        print("MQTT disconnected.")

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = handle_mqtt_message

    try:
        client.connect(
            MQTT_HOST,
            MQTT_PORT,
            keepalive=60
        )

        client.loop_start()
        app.state.mqtt_client = client

    except Exception as e:
        print(f"MQTT connection error: {e}")

    yield

    if app.state.mqtt_client:
        client.loop_stop()
        client.disconnect()

    print("FastAPI application stopped.")



app = FastAPI(
    title="The Anomector API",
    description="Predictive Maintenance and Anomaly Detection System",
    version="1.0.0",
    lifespan=lifespan
)



@app.get("/")
def home():
    return FileResponse(DASHBOARD_FILE)



@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "mqtt_connected": getattr(
            app.state, "mqtt_connected", False
        )
    }



@app.get("/api/model")
def model_info():
    return {
        "model": "Autoencoder",
        "status": "loaded",
        "threshold": detector.threshold,
        "window": detector.window,
        "sensors": detector.sensors,
        "features_count": len(detector.features)
    }


@app.get("/api/state")
def get_state():
    return state.snapshot()


@app.post("/api/chat")
def chat(request: ChatRequest):
    context = state.snapshot()

    reply = answer_from_state(
        request.message,
        context
    )

    return {
        "reply": reply
    }
