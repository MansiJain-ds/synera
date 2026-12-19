"""
core/mqtt_bridge.py
Optional MQTT door into the unified layer (for real IoT devices such as an ESP32 + DS18B20).
Topic:    synera/<store_id>/<source>/<event_type>        e.g.  synera/101/machine/temperature
Payload:  {"entity_id": "1", "value": -18.4, "ts": 1796374580, "metadata": {"kind": "freezer"}}
Needs:    pip install paho-mqtt     and a broker (for example Mosquitto) at MQTT_HOST:MQTT_PORT.
Run:      python -m core.mqtt_bridge
"""
import json
import os

from core.ingest import ingest_events


def parse_message(topic, payload_bytes):
    """Turn one MQTT message into an event dict. Raises ValueError on a bad topic or payload."""
    parts = topic.split("/")
    if len(parts) != 4 or parts[0] != "synera":
        raise ValueError("topic must look like synera/<store_id>/<source>/<event_type>, got %r" % topic)
    try:
        data = json.loads(payload_bytes.decode("utf-8")) if payload_bytes else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("payload is not valid JSON")
    if not isinstance(data, dict):
        raise ValueError("payload must be a JSON object")
    data.update(store_id=parts[1], source=parts[2], event_type=parts[3])
    return data


def run():
    import paho.mqtt.client as mqtt     # imported here so the rest of SYNERA works without paho
    host, port = os.getenv("MQTT_HOST", "localhost"), int(os.getenv("MQTT_PORT", "1883"))

    def on_message(_client, _userdata, msg):
        try:
            result = ingest_events([parse_message(msg.topic, msg.payload)], actor="mqtt")
            if result["rejected"]:
                print("[MQTT] rejected:", result["errors"])
        except ValueError as exc:
            print("[MQTT] bad message:", exc)

    client = mqtt.Client()
    client.on_connect = lambda c, *_: c.subscribe("synera/#")
    client.on_message = on_message
    client.connect(host, port)
    print("[MQTT] listening on %s:%d, topic synera/#" % (host, port))
    client.loop_forever()


if __name__ == "__main__":
    from core.models import init_db
    init_db()
    run()
