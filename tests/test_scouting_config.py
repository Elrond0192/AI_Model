from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

import basketball_ai.admin_web.app as admin
from basketball_ai.scenarios import scouting_config as cfg
from tests.test_scouting_report import _data


def test_defaults_resolve_with_global_and_scope_overrides():
    config = cfg.ScoutingConfig.build({"tier.a": 80}, {"lba:rs": {"tier.a": 90, "comparables.count": 5}}, version=2)
    default = cfg.ScoutingConfig().resolve("LBA", "RS")
    assert default.source == "default" and default.tier_cuts == (75.0, 65.0, 55.0)
    assert config.resolve("SERIE_A", "RS").tier_cuts[0] == 80 and config.resolve("SERIE_A", "RS").source == "global"
    scoped = config.resolve("lba", "rs")
    assert scoped.tier_cuts[0] == 90 and scoped["comparables.count"] == 5 and scoped.source == "override"
    assert config.resolve("LBA", "PO").source == "global"
    assert scoped.rank_weights == pytest.approx({"fit": 0.4, "bb": 0.4, "pred": 0.2})


@pytest.mark.parametrize("global_values, overrides, message", [
    ({"tier.a": 60}, {}, "A > B > C"),
    ({"nope": 1}, {}, "sconosciuto"),
    ({"tier.a": "x"}, {}, "non numerico"),
    ({"age.prospect_max": 30}, {}, "crescenti"),
    ({"rank.fit": 0, "rank.bb": 0, "rank.pred": 0}, {}, "maggiore di zero"),
    ({"comparables.count": 2.5}, {}, "intero"),
    ({"reliability.min_games": 999}, {}, "tra"),
    ({}, {"LBA": {"tier.a": 80}}, "ambito"),
    ({}, {"LBA:RS": {"tier.b": 99}}, "A > B > C"),
    ({"role.rotation": 100, "role.starter": 50}, {}, "opportunità"),
])
def test_invalid_configurations_are_rejected_with_a_clear_message(global_values, overrides, message):
    with pytest.raises(ValueError, match=message):
        cfg.ScoutingConfig.build(global_values, overrides)


def test_store_versions_history_rollback_and_conflicts(tmp_path):
    store = cfg.ScoutingConfigStore(tmp_path)
    assert store.load().version == 0 and store.load().status == "default"
    first = store.save({"tier.a": 80}, {}, actor="admin", note="uno", base_version=0)
    second = store.save({"tier.a": 85}, {"LBA:RS": {"comparables.count": 1}}, actor="admin", base_version=1)
    assert (first.version, second.version) == (1, 2)
    assert store.load().resolve("LBA", "RS")["comparables.count"] == 1
    with pytest.raises(cfg.ScoutingConfigConflict):
        store.save({}, {}, actor="other", base_version=1)
    restored = store.rollback(1, actor="admin")
    assert restored.version == 3 and restored.global_values == {"tier.a": 80} and restored.overrides == {}
    assert [row["version"] for row in store.history()] == [3, 2, 1]
    with pytest.raises(ValueError, match="non trovata"):
        store.rollback(99, actor="admin")


def test_a_broken_or_invalid_file_falls_back_to_defaults(tmp_path):
    store = cfg.ScoutingConfigStore(tmp_path)
    store.dir.mkdir(parents=True)
    store.path.write_text("{not json", encoding="utf-8")
    broken = store.load()
    assert broken.status == "invalid_file_using_defaults" and broken.resolve().tier_cuts == (75.0, 65.0, 55.0)
    store.path.write_text('{"version": 4, "global": {"tier.a": 10}, "overrides": {}}', encoding="utf-8")
    assert store.load().status == "invalid_file_using_defaults"


def test_a_saved_file_is_picked_up_by_a_running_reader(tmp_path):
    reader = cfg.ScoutingConfigStore(tmp_path)
    assert reader.load().version == 0
    cfg.ScoutingConfigStore(tmp_path).save({"tier.a": 90}, {}, actor="admin")
    assert reader.load().resolve().tier_cuts[0] == 90


def test_apply_suggestion_targets_global_or_scope(tmp_path):
    store = cfg.ScoutingConfigStore(tmp_path)
    suggestion = {"rank.fit": 0.3, "rank.bb": 0.5, "rank.pred": 0.2, "tier.a": 80.0, "tier.b": 70.0, "tier.c": 60.0}
    cfg.apply_suggestion(store, suggestion, "global", actor="a", note="g")
    cfg.apply_suggestion(store, {"tier.a": 90.0}, "lba:rs", actor="a", note="s")
    config = store.load()
    assert config.global_values["rank.bb"] == 0.5 and config.overrides == {"LBA:RS": {"tier.a": 90.0}}
    with pytest.raises(ValueError):
        cfg.apply_suggestion(store, {}, "global", actor="a", note="x")
    with pytest.raises(ValueError, match="ambito"):
        cfg.apply_suggestion(store, suggestion, "LBA", actor="a", note="x")


def test_every_spec_default_is_valid_and_documented():
    cfg.validate_resolved(dict(cfg.DEFAULT_VALUES))
    for spec in cfg.specs_for_ui():
        assert spec["label"] and spec["help"] and spec["min"] <= spec["default"] <= spec["max"]


# --- admin API -------------------------------------------------------------

@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(admin, "MODEL_ROOT", tmp_path)
    audit: list[tuple] = []
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: audit.append(args))
    admin.app.dependency_overrides[admin._user_from_request] = lambda: {"username": "boss", "role": "admin"}
    test_client = TestClient(admin.app)
    test_client.cookies.set(admin.CSRF_COOKIE, "tok")
    test_client.headers.update({"X-CSRF-Token": "tok"})
    test_client.audit = audit  # type: ignore[attr-defined]
    yield test_client
    admin.app.dependency_overrides.clear()


def test_admin_api_requires_administrator_role(client):
    admin.app.dependency_overrides[admin._user_from_request] = lambda: {"username": "an", "role": "analyst"}
    assert client.get("/admin-api/scouting/config").status_code == 403
    assert client.put("/admin-api/scouting/config", json={"global": {}}).status_code == 403


def test_admin_api_saves_validates_and_rolls_back(client):
    overview = client.get("/admin-api/scouting/config").json()
    assert overview["config"]["version"] == 0 and len(overview["specs"]) == len(cfg.PARAM_SPECS)
    saved = client.put("/admin-api/scouting/config", json={
        "global": {"tier.a": 80}, "overrides": {"LBA:RS": {"comparables.count": 1}}, "note": "prova", "base_version": 0,
    })
    assert saved.status_code == 200 and saved.json()["config"]["version"] == 1
    assert saved.json()["history"][0]["scopes"] == ["LBA:RS"]
    assert client.put("/admin-api/scouting/config", json={"global": {"tier.a": 10}}).status_code == 400
    assert client.put("/admin-api/scouting/config", json={"global": {}, "base_version": 0}).status_code == 409
    rolled = client.post("/admin-api/scouting/config/rollback", json={"version": 1})
    assert rolled.status_code == 200 and rolled.json()["config"]["version"] == 2
    assert client.post("/admin-api/scouting/config/rollback", json={"version": 50}).status_code == 400
    assert [a[0] for a in client.audit] == ["scouting_config_saved", "scouting_config_rolled_back"]


def test_admin_api_calibration_job_then_apply(client, monkeypatch):
    monkeypatch.setattr(admin.STATE, "data", None)
    body = {"competition": "RS", "min_season": 2022, "max_season": 2023}
    assert client.post("/admin-api/scouting/calibrate", json=body).status_code == 409
    monkeypatch.setattr(admin.STATE, "data", _data())
    monkeypatch.setattr(admin, "BBRatingEngine", lambda *a, **k: None)
    report = {"status": "calibrated", "samples": 321, "competition": "RS", "suggested": {"tier.a": 88.0, "tier.b": 70.0, "tier.c": 50.0}}
    import basketball_ai.scenarios.scouting_calibration as calibration
    monkeypatch.setattr(calibration, "calibrate_scouting", lambda *a, **k: report)
    assert client.post("/admin-api/scouting/calibrate", json={**body, "league_key": "NOPE"}).status_code == 400
    started = client.post("/admin-api/scouting/calibrate", json={**body, "league_key": "L10"})
    assert started.status_code == 200
    for _ in range(50):
        status = client.get("/admin-api/scouting/calibrate").json()
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)
    assert status["status"] == "completed" and status["report"]["suggested"]["tier.a"] == 88.0
    applied = client.post("/admin-api/scouting/calibrate/apply", json={"scope": "L10:RS", "base_version": 0})
    assert applied.status_code == 200
    assert applied.json()["config"]["overrides"] == {"L10:RS": report["suggested"]}


def test_admin_api_preview_uses_unsaved_parameters(client, monkeypatch):
    monkeypatch.setattr(admin.STATE, "data", _data())
    monkeypatch.setattr(admin, "BBRatingEngine", lambda *a, **k: None)
    body = {"season": 2024, "competition": "RS", "league_key": "L10", "archetype": "playmaker", "top_n": 3}
    normal = client.post("/admin-api/scouting/preview", json=body).json()
    assert normal["candidates"] and normal["support"]["scouting_config"]["source"] == "default"
    forced = client.post("/admin-api/scouting/preview", json={
        **body, "global": {"tier.a": 100, "tier.b": 99, "tier.c": 98, "comparables.count": 0},
    }).json()
    assert {c["tier"] for c in forced["candidates"]} == {"D_profondita"}
    assert all(c["comparables"] == [] for c in forced["candidates"])
    assert client.post("/admin-api/scouting/preview", json={**body, "global": {"tier.a": 1}}).status_code == 400
    assert cfg.ScoutingConfigStore(admin.MODEL_ROOT).load().version == 0  # preview never saves
