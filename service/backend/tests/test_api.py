import base64
import io
import json
import os
import tempfile
from pathlib import Path

TMP = Path(tempfile.mkdtemp())
os.environ["LD_DATA_DIR"] = str(TMP / "data")
os.environ["LD_STORAGE_DIR"] = str(TMP / "storage")
os.environ["LD_ARTIFACTS_DIR"] = str(TMP / "artifacts")

from core.config import GEO, LAYERS, FIRES, ARTIFACTS, ensure_dirs
from core import geo
ensure_dirs()
REG = {"type": "Feature", "properties": {"id": 1, "name": "Иркутская область"},
       "geometry": {"type": "Polygon", "coordinates": [[[100, 52], [101, 52], [101, 53], [100, 53], [100, 52]]]}}
geo.save_json(GEO / "region.geojson", REG)
D1 = {"type": "Feature", "properties": {"id": 11, "name": "Район А"}, "geometry": REG["geometry"]}
geo.save_json(GEO / "districts.geojson", {"type": "FeatureCollection", "features": [D1]})
geo.save_json(GEO / "districts" / "11.geojson", D1)
geo.save_json(LAYERS / "settlements" / "all.geojson", {"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"name": "Тест", "population": 1000},
     "geometry": {"type": "Point", "coordinates": [100.5, 52.5]}}]})
geo.save_json(FIRES / "points.geojson", {"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"id": i, "date": f"2024-0{m}-15", "year": 2024, "month": m,
                                       "day": 15, "area_ha": 10, "district_id": 11},
     "geometry": {"type": "Point", "coordinates": [100.5, 52.5]}} for i, m in enumerate([5, 6, 7, 8])]})
geo.save_json(FIRES / "burned.geojson", {"type": "FeatureCollection", "features": []})
(ARTIFACTS / "metrics.json").write_text(json.dumps({"horizons": {"24": {"cat": {"roc_auc": 0.8}}}}), encoding="utf-8")

import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app import security as sec


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(sec, "check_captcha", lambda cid, text: None)
    with TestClient(app) as c:
        yield c


def _register(client, login="user1"):
    return client.post("/api/auth/register", json={
        "login": login, "password": "secret1", "full_name": "Иванов И.И.",
        "email": f"{login}@t.ru", "captcha_id": "x", "captcha_text": "x"})


def test_health(client):
    assert client.get("/api/health").status_code == 200


def test_auth_required(client):
    assert client.get("/api/auth/me").status_code == 401


def test_register_login_me(client):
    assert _register(client).status_code == 200
    assert client.get("/api/auth/me").json()["login"] == "user1"
    client.post("/api/auth/logout")
    assert client.post("/api/auth/login", json={"login": "user1", "password": "secret1"}).status_code == 200
    assert client.post("/api/auth/login", json={"login": "user1", "password": "bad"}).status_code == 401


def test_settings(client):
    _register(client, "user2")
    r = client.put("/api/auth/settings", json={"model": "cat", "horizon": 48, "export_format": "jpeg"})
    assert r.json()["model"] == "cat" and r.json()["horizon"] == 48
    assert client.put("/api/auth/settings", json={"model": "lr"}).status_code == 400


def test_geo(client):
    _register(client, "user3")
    assert client.get("/api/geo/districts").json()[0]["id"] == 11
    assert client.get("/api/geo/region").json()["properties"]["name"] == "Иркутская область"


def test_fires_filter(client):
    _register(client, "user4")
    r = client.get("/api/fires/points?start=2024-06-01&end=2024-08-31&exclude=7")
    assert len(r.json()["features"]) == 2


def test_csv_export_to_storage(client):
    _register(client, "user5")
    assert client.get("/api/fires/points?format=csv&save=1").status_code == 200
    assert len(client.get("/api/storage/files").json()) == 1


def test_forecast_requires_weather(client):
    _register(client, "user6")
    r = client.post("/api/forecast/run", json={"horizon": 24})
    assert r.status_code == 400 and "погоды" in r.json()["detail"]


def test_report_jpeg_pdf(client):
    from PIL import Image
    _register(client, "user7")
    b = io.BytesIO(); Image.new("RGB", (50, 30), (200, 50, 50)).save(b, "PNG")
    url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    for fmt in ("jpeg", "pdf"):
        assert client.post("/api/storage/report",
                           json={"name": "t", "format": fmt, "data_url": url}).status_code == 200


def test_guest_restrictions(client):
    client.post("/api/auth/guest")
    assert client.get("/api/auth/me").json()["is_guest"] is True
    assert client.get("/api/storage/files").status_code == 403
    assert client.get("/api/fires/points").status_code == 200


def test_methods_metrics(client):
    client.post("/api/auth/guest")
    assert client.get("/api/info/methods").json()["metrics"]["horizons"]["24"]["cat"]["roc_auc"] == 0.8