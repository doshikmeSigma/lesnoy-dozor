from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert r.json()["rows"] > 0


def test_meta_and_dates():
    meta = client.get("/api/meta").json()
    assert meta["region"] == "Иркутская область"
    assert meta["features"] == 140
    assert "v4" in meta["model"]
    dates = client.get("/api/dates").json()["dates"]
    assert len(dates) > 0
    assert "date" in dates[0]


def test_risk_and_alerts():
    date = client.get("/api/meta").json()["default_date"]
    risk = client.get("/api/risk", params={"date": date})
    assert risk.status_code == 200
    cells = risk.json()["cells"]
    assert len(cells) > 0
    assert 1 <= cells[0]["risk_level"] <= 5
    assert cells[0]["prob_cal"] is not None
    alerts = client.get("/api/alerts", params={"date": date, "limit": 5}).json()["alerts"]
    assert len(alerts) == 5
    assert alerts[0]["prob"] >= alerts[-1]["prob"]


def test_backtest():
    data = client.get("/api/backtest").json()
    assert data["test"]["pr_auc"] > data["test"]["pr_auc_random"]
    assert len(data["gains"]) > 0
    assert data["calibration"]["ece_isotonic"] < data["calibration"]["ece_raw"]
    assert data["spatial_cv"]["mean_pr_auc"] > data["test"]["pr_auc_random"]


def test_predict():
    r = client.get("/api/predict", params={"cell_x": -616, "cell_y": -138, "date": "2025-06-24"})
    assert r.status_code == 200
    data = r.json()
    assert 0 <= data["prob_model"] <= 1
    assert abs(data["prob_model"] - data["prob_stored"]) < 0.01
    assert data["features"] == 140
    assert "ensemble" in data["model"]
    assert client.get("/api/predict", params={"cell_x": 0, "cell_y": 0, "date": "1900-01-01"}).status_code == 404


def test_dataset():
    data = client.get("/api/dataset").json()
    assert data["region"] == "Иркутская область"
    assert len(data["sources"]) >= 4


def test_bad_date_and_limit():
    assert client.get("/api/risk", params={"date": "1900-01-01"}).status_code == 404
    assert client.get("/api/alerts", params={"date": "2025-07-12", "limit": 0}).status_code == 422
