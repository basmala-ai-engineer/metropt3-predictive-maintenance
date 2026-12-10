"""
sensor_publisher.py
===================
Pretends to be the compressor's sensors: reads the RAW MetroPT-3 csv and
publishes one reading at a time to an MQTT topic (no preprocessing at all).

Example:
    python sensor_publisher.py --topic metropt3/demo/sensors \
        --csv "MetroPT3(AirCompressor).csv" --start "2020-04-17 18:00:00" --rows 5000 --delay 0.02

Needs: pip install paho-mqtt pandas
"""
import argparse
import json
import sys
import time

SENSORS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
BINARY = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]


def iter_messages(csv_path, start, rows):
    """Yield raw readings (dicts) starting at `start`. No feature engineering here."""
    import pandas as pd

    df = pd.read_csv(csv_path, usecols=["timestamp"] + SENSORS + BINARY)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] >= pd.Timestamp(start)].head(rows).copy()
    if df.empty:
        raise SystemExit(f"No rows at/after {start} in {csv_path}")
    df[BINARY] = df[BINARY].astype(int)
    ts = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist()
    for t, rec in zip(ts, df[SENSORS + BINARY].to_dict("records")):
        yield {"timestamp": t, **rec}


def make_client(mqtt):
    if hasattr(mqtt, "CallbackAPIVersion"):  # paho-mqtt >= 2.0
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    return mqtt.Client()  # paho-mqtt 1.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="MetroPT3(AirCompressor).csv")
    ap.add_argument("--host", default="broker.hivemq.com")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--topic", required=True)
    ap.add_argument("--start", default="2020-04-17 18:00:00")
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--delay", type=float, default=0.02, help="seconds between messages")
    args = ap.parse_args()

    import paho.mqtt.client as mqtt

    client = make_client(mqtt)
    client.connect(args.host, args.port, keepalive=60)
    client.loop_start()

    sent = 0
    last = None
    for msg in iter_messages(args.csv, args.start, args.rows):
        last = client.publish(args.topic, json.dumps(msg), qos=1)
        sent += 1
        time.sleep(args.delay)
    last = client.publish(args.topic, json.dumps({"event": "end"}), qos=1)
    last.wait_for_publish(timeout=10)
    client.loop_stop()
    client.disconnect()
    print(f"published {sent} readings to {args.host}:{args.port} topic={args.topic}")


if __name__ == "__main__":
    sys.exit(main())
