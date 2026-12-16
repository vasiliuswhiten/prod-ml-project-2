"""Сервис мониторинга: регулярный расчёт дрейфа + приём оповещений Alertmanager.

    python -m app.monitor

* каждые DRIFT_INTERVAL_SECONDS берёт из Redis диалоги, которые не обновлялись
  DRIFT_IDLE_SECONDS (то есть, скорее всего, закончились), считает PSI признаков и
  предсказаний относительно monitoring/reference.json, отдаёт результат метриками
  на :9101/metrics и кладёт последний отчёт в Redis (ключ drift:last_report);
* POST /alerts — webhook для Alertmanager: пишет алерт в лог и, если заданы
  TELEGRAM_BOT_TOKEN и TELEGRAM_CHAT_ID, пересылает его в Telegram.
"""
import json
import logging
import os
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, generate_latest

from . import drift
from .storage import TTL_SECONDS

log = logging.getLogger("monitor")

REGISTRY = CollectorRegistry()
FEATURE_PSI = Gauge("drift_feature_psi", "PSI признака относительно train", ["feature"], registry=REGISTRY)
DRIFTED_SHARE = Gauge("drift_features_drifted_share", "Доля признаков с PSI > 0.2", registry=REGISTRY)
PSI_MAX = Gauge("drift_feature_psi_max", "Максимальный PSI по признакам", registry=REGISTRY)
PRED_PSI = Gauge("drift_prediction_psi", "PSI распределения вероятностей модели", registry=REGISTRY)
PRED_MEAN = Gauge("drift_prediction_mean", "Средняя вероятность бота в окне", registry=REGISTRY)
PRED_MEAN_REF = Gauge("drift_prediction_mean_reference", "Средняя вероятность бота на train", registry=REGISTRY)
SAMPLE = Gauge("drift_sample_size", "Число участников в окне мониторинга", registry=REGISTRY)
LAST_RUN = Gauge("drift_last_run_timestamp_seconds", "Время последнего успешного расчёта", registry=REGISTRY)
DURATION = Gauge("drift_run_duration_seconds", "Длительность последнего расчёта", registry=REGISTRY)
RUNS = Counter("drift_runs_total", "Запуски расчёта дрейфа", ["status"], registry=REGISTRY)
ALERTS = Counter("alerts_received_total", "Полученные от Alertmanager оповещения", ["alertname", "status"],
                 registry=REGISTRY)


def recent_dialogs(r, idle_seconds, limit):
    """Диалоги из Redis, в которые никто не писал последние idle_seconds (TTL обновляется при записи)."""
    out = []
    for key in r.scan_iter(match="dlg:*", count=500):
        ttl = r.ttl(key)
        if ttl is None or ttl < 0 or TTL_SECONDS - ttl < idle_seconds:
            continue
        raw = r.hgetall(key)
        msgs = [tuple(json.loads(v)) for _, v in sorted(raw.items(), key=lambda kv: int(kv[0]))]
        if msgs:
            out.append([(int(p), t) for p, t in msgs])
        if len(out) >= limit:
            break
    return out


def run_once(r, ref, model=None, idle_seconds=60, limit=2000):
    t = time.time()
    try:
        dialogs = recent_dialogs(r, idle_seconds, limit)
        report = drift.compare(ref, dialogs, model)
        SAMPLE.set(report["sample_rows"])
        for name, v in report["features"].items():
            FEATURE_PSI.labels(name).set(v)
        if report["features"]:
            DRIFTED_SHARE.set(report["drifted_share"])
            PSI_MAX.set(report["psi_max"])
        if "prediction_psi" in report:
            PRED_PSI.set(report["prediction_psi"])
            PRED_MEAN.set(report["prediction_mean"])
            PRED_MEAN_REF.set(report["prediction_mean_ref"])
        report["timestamp"] = t
        r.set("drift:last_report", json.dumps(report))
        LAST_RUN.set(t)
        RUNS.labels("ok").inc()
        log.info("drift: rows=%s drifted_share=%s prediction_psi=%s", report["sample_rows"],
                 report.get("drifted_share"), report.get("prediction_psi"))
        return report
    except Exception:
        RUNS.labels("error").inc()
        log.exception("drift run failed")
        return None
    finally:
        DURATION.set(time.time() - t)


def notify(alert_payload):
    """Обработка webhook Alertmanager: лог + (опционально) Telegram."""
    lines = []
    for a in alert_payload.get("alerts", []):
        name = a.get("labels", {}).get("alertname", "?")
        status = a.get("status", "?")
        ALERTS.labels(name, status).inc()
        summary = a.get("annotations", {}).get("summary", "")
        lines.append(f"[{status.upper()}] {name}: {summary}")
    text = "\n".join(lines)
    if text:
        log.warning("ALERT\n%s", text)
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if text and token and chat:
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=10)
        except Exception:  # noqa: BLE001
            log.exception("telegram notify failed")
    return lines


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/metrics":
            self._send(200, generate_latest(REGISTRY), CONTENT_TYPE_LATEST)
        elif self.path == "/health":
            self._send(200, b"ok")
        else:
            self._send(404, b"not found")

    def do_POST(self):  # noqa: N802
        if self.path != "/alerts":
            return self._send(404, b"not found")
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except ValueError:
            return self._send(400, b"bad json")
        notify(payload)
        self._send(200, b"ok")

    def log_message(self, *args):
        pass


def serve(port):
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():  # pragma: no cover - бесконечный цикл, логика покрыта тестами run_once/notify
    import joblib
    import redis
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    interval = int(os.getenv("DRIFT_INTERVAL_SECONDS", "300"))
    idle = int(os.getenv("DRIFT_IDLE_SECONDS", "60"))
    limit = int(os.getenv("DRIFT_MAX_DIALOGS", "2000"))
    ref = drift.load_reference(os.getenv("REFERENCE_PATH", "/srv/monitoring/reference.json"))
    model_path = os.getenv("MODEL_PATH", "/models/model.joblib")
    model = joblib.load(model_path).compile() if os.path.exists(model_path) else None
    r = redis.Redis.from_url(os.environ["REDIS_URL"], socket_timeout=10)
    serve(int(os.getenv("MONITOR_PORT", "9101")))
    log.info("monitor started: interval=%ss idle=%ss model=%s", interval, idle, model is not None)
    while True:
        run_once(r, ref, model, idle, limit)
        time.sleep(interval)


if __name__ == "__main__":  # pragma: no cover
    main()
