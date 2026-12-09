"""
detector.py
===========
Streaming anomaly detector for the MetroPT-3 air compressor.

It takes ONE raw sensor reading at a time (exactly what arrives from MQTT),
does the same preprocessing as the training notebook by itself, and returns
the autoencoder reconstruction error.

Preprocessing done internally (identical to the metropt3 notebook):
  * a new "segment" starts when the gap between two readings is > 60 seconds
  * rolling mean / rolling std (window = 6, std uses ddof=1 like pandas)
    per analog sensor, computed inside the current segment only
  * rate_of_change = (value - previous value) / seconds since previous reading
  * StandardScaler (mean / scale saved from training)
  * autoencoder forward pass (pure numpy, no torch needed)

The first (window - 1) readings of every segment cannot produce features, so
they are reported as `ready = False` (warm-up).

Needs the files written by the training notebook in `artifacts/`:
    config.json, scaler.json, weights.npz
"""
import json
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np


class AnomalyDetector:
    def __init__(self, artifacts_dir="artifacts"):
        d = Path(artifacts_dir)
        cfg = json.loads((d / "config.json").read_text())
        sc = json.loads((d / "scaler.json").read_text())
        w = np.load(d / "weights.npz")

        self.features = list(cfg["features"])
        self.sensors = list(cfg["sensors"])
        self.window = int(cfg["window"])
        self.gap_seconds = float(cfg["segment_gap_seconds"])
        self.threshold = float(cfg["threshold"])

        self._mean = np.asarray(sc["mean"], dtype=np.float64)
        self._scale = np.asarray(sc["scale"], dtype=np.float64)
        self._layers = [
            (w[f"W{i}"].astype(np.float64), w[f"b{i}"].astype(np.float64), bool(relu))
            for i, relu in enumerate(cfg["layers_relu"])
        ]
        if len(self.features) != len(self._mean):
            raise ValueError("features and scaler sizes do not match")
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        """Forget the history (called automatically when a time gap is seen)."""
        self._buf = deque(maxlen=self.window)
        self._last_ts = None
        self._last_x = None

    # ------------------------------------------------------------------ model
    def reconstruct(self, z):
        """Autoencoder forward pass on scaled input. z: (n_features,) or (n, n_features)."""
        a = np.asarray(z, dtype=np.float64)
        for W, b, relu in self._layers:
            a = a @ W.T + b
            if relu:
                a = np.maximum(a, 0.0)
        return a

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _parse_ts(value):
        if isinstance(value, datetime):
            return value
        return datetime.fromisoformat(str(value))

    def _result(self, ts, status, **extra):
        out = {
            "timestamp": str(ts) if ts is not None else None,
            "status": status,  # ok | warmup | invalid | out_of_order
            "ready": status == "ok",
            "error": None,
            "threshold": self.threshold,
            "is_anomaly": None,
            "warmup_remaining": 0,
            "top_features": [],
        }
        out.update(extra)
        return out

    # ------------------------------------------------------------------- main
    def score(self, record):
        """
        record: dict with "timestamp" + the raw analog sensors, e.g.
            {"timestamp": "2020-04-18 10:00:10", "TP2": -0.01, "TP3": 9.3, ...}
        Extra keys (COMP, DV_eletric, ...) are ignored.
        """
        ts_raw = record.get("timestamp") if isinstance(record, dict) else None
        try:
            ts = self._parse_ts(record["timestamp"])
            x = np.array([float(record[s]) for s in self.sensors], dtype=np.float64)
        except (KeyError, ValueError, TypeError):
            return self._result(ts_raw, "invalid")
        if not np.all(np.isfinite(x)):
            return self._result(ts_raw, "invalid")

        # --- segment logic: same rule as the notebook (gap > 60 s => new segment)
        dt = None
        if self._last_ts is not None:
            dt = (ts - self._last_ts).total_seconds()
            if dt <= 0:
                return self._result(ts_raw, "out_of_order")
            if dt > self.gap_seconds:
                self.reset()
                dt = None

        rate = (x - self._last_x) / dt if dt is not None else None
        self._buf.append(x)
        self._last_ts, self._last_x = ts, x

        if rate is None or len(self._buf) < self.window:
            return self._result(
                ts_raw, "warmup", warmup_remaining=self.window - len(self._buf)
            )

        # --- build the 28 features by name (order comes from config.json)
        win = np.stack(self._buf)  # (window, n_sensors)
        mean, std = win.mean(axis=0), win.std(axis=0, ddof=1)
        vals = {}
        for i, s in enumerate(self.sensors):
            vals[s] = x[i]
            vals[f"{s}_rolling_mean_{self.window}"] = mean[i]
            vals[f"{s}_rolling_std_{self.window}"] = std[i]
            vals[f"{s}_rate_of_change"] = rate[i]
        vec = np.array([vals[f] for f in self.features], dtype=np.float64)

        # --- scale + autoencoder
        z = (vec - self._mean) / self._scale
        sq = (z - self.reconstruct(z)) ** 2
        err = float(sq.mean())

        top = np.argsort(sq)[::-1][:3]
        total = float(sq.sum()) or 1.0
        return self._result(
            ts_raw,
            "ok",
            error=err,
            is_anomaly=bool(err > self.threshold),
            top_features=[(self.features[i], float(sq[i] / total)) for i in top],
        )
