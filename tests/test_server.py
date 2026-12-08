"""Web backend: option discovery, validation and the CLI command it builds (no pipeline run)."""

import io

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from server import app as srv  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(srv, "DATA_DIR", tmp_path)
    submitted = []
    monkeypatch.setattr(srv._pool, "submit", lambda fn, job, src: submitted.append((job, src)))
    c = TestClient(srv.app)
    c.submitted = submitted
    return c


def test_options_come_from_the_cli(client):
    names = {c["name"]: c for c in client.get("/api/options").json()["choices"]}
    assert {"style", "bg", "vectorizer", "engine", "line_method"} <= set(names)
    assert "rembg" in [o["id"] for o in names["bg"]["choices"]]
    assert names["style"]["default"] == "both"
    flags = {f["name"]: f for f in client.get("/api/options").json()["flags"]}
    assert flags["no_denoise"]["inverted"] and flags["no_denoise"]["label"] == "Denoise"
    assert "rig" not in flags and "json_only" not in flags


def test_inverted_flags(client):
    png = ("hero.png", io.BytesIO(b"x"), "image/png")
    client.post("/api/jobs", files={"image": png}, data={"no_denoise": "false", "no_outline": "true"})
    job, src = client.submitted[0]
    cmd = srv.build_command(job, src)
    assert "--no-denoise" in cmd and "--no-outline" not in cmd


def test_model_registry_labels(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("models")
    fake.catalog = lambda: {"background": {"flag": "--bg", "label": "Background removal model", "default": "auto",
                                           "choices": [{"id": "rembg", "label": "U2-Net", "description": "d",
                                                        "download_mb": 176, "available": False}]}}
    monkeypatch.setitem(sys.modules, "models", fake)
    choices, _ = srv.discover_options()
    bg = next(c for c in choices if c["name"] == "bg")
    assert bg["label"] == "Background removal model" and bg["group"] == "models"
    rembg = next(o for o in bg["choices"] if o["id"] == "rembg")
    assert rembg["label"] == "U2-Net" and rembg["available"] is False and rembg["download_mb"] == 176


def test_job_builds_cli_command(client):
    r = client.post(
        "/api/jobs",
        files={"image": ("hero.png", io.BytesIO(b"\x89PNG fake"), "image/png")},
        data={"bg": "threshold", "vectorizer": "vtracer", "colors": "12", "animate": "true", "engine": "workbench"},
    )
    assert r.status_code == 200, r.text
    job, src = client.submitted[0]
    assert src.read_bytes() == b"\x89PNG fake"
    cmd = srv.build_command(job, src)
    joined = " ".join(cmd)
    for part in ["--bg threshold", "--vectorizer vtracer", "--colors 12", "--engine workbench", "--style both"]:
        assert part in joined
    assert "--mp4" in cmd and job.options["rig"]


def test_rejects_unknown_choice_and_bad_file(client):
    png = ("hero.png", io.BytesIO(b"x"), "image/png")
    assert client.post("/api/jobs", files={"image": png}, data={"bg": "magic"}).status_code == 422
    assert client.post("/api/jobs", files={"image": ("a.exe", io.BytesIO(b"x"))}).status_code == 400
    png = ("hero.png", io.BytesIO(b"x"), "image/png")
    assert client.post("/api/jobs", files={"image": png}, data={"colors": "999"}).status_code == 422


def test_file_route_only_serves_known_outputs(client):
    r = client.post("/api/jobs", files={"image": ("hero.png", io.BytesIO(b"x"), "image/png")})
    jid = r.json()["id"]
    assert client.get(f"/api/jobs/{jid}/files/..%2Finput.png").status_code == 404
    assert client.get(f"/api/jobs/{jid}/files/render.png").status_code == 404
    (srv._jobs[jid].dir / "render.png").write_bytes(b"png")
    assert client.get(f"/api/jobs/{jid}/files/render.png").content == b"png"


def test_3d_options_and_command(client):
    opts = client.get("/api/options?pipeline=3d").json()
    names = {c["name"]: c for c in opts["choices"]}
    assert {"mesh_model", "skeleton_model", "skinning", "texture", "bg_model", "side_view"} <= set(names)
    mesh = {o["id"]: o for o in names["mesh_model"]["choices"]}
    assert mesh["hunyuan3d-mini-turbo"]["vram_gb"] > 0 and "Hunyuan" in mesh["hunyuan3d-mini-turbo"]["license"]
    # the preselected model is one that can run in this install
    assert mesh[names["mesh_model"]["default"]]["available"]
    assert "no_ik" in {f["name"] for f in opts["flags"]}

    r = client.post(
        "/api/jobs",
        files={"image": ("front.png", io.BytesIO(b"F"), "image/png"), "back": ("b.png", io.BytesIO(b"B"), "image/png")},
        data={"pipeline": "3d", "mesh_model": "inflate", "skeleton_model": "template", "num_parts": "8",
              "fbx": "true", "animate3d": "true", "no_ik": "false"},
    )
    assert r.status_code == 200, r.text
    job, src = client.submitted[-1]
    assert job.pipeline == "3d" and (job.dir / "back.png").read_bytes() == b"B"
    cmd = srv.build_command_3d(job, src)
    joined = " ".join(cmd)
    for part in ["main3d.py", "--mesh-model inflate", "--skeleton-model template", "--num-parts 8", "--back",
                 "--fbx", "--glb", "--mp4", "--no-ik"]:  # IK box unticked -> --no-ik
        assert part in joined, part
    assert "--side " not in joined
    bad = client.post("/api/jobs", files={"image": ("f.png", io.BytesIO(b"x"), "image/png")},
                      data={"pipeline": "3d", "mesh_model": "magic"})
    assert bad.status_code == 422


def test_detail_options(client):
    png = ("hero.png", io.BytesIO(b"x"), "image/png")
    data = {"max_size": "2048", "epsilon": "0.5", "smooth": "2", "min_area": "60"}
    assert client.post("/api/jobs", files={"image": png}, data=data).status_code == 200
    job, src = client.submitted[0]
    joined = " ".join(srv.build_command(job, src))
    for part in ["--max-size 2048", "--epsilon 0.5", "--smooth 2", "--min-area 60.0"]:
        assert part in joined
    # Defaults match the CLI's when the fields are left out.
    png = ("hero.png", io.BytesIO(b"x"), "image/png")
    client.post("/api/jobs", files={"image": png})
    joined = " ".join(srv.build_command(*client.submitted[1]))
    for part in ["--max-size 1024", "--epsilon 1.0", "--smooth 1", "--min-area 30.0"]:
        assert part in joined
    for bad in ({"max_size": "99999"}, {"epsilon": "-1"}, {"smooth": "1.5"}):
        png = ("hero.png", io.BytesIO(b"x"), "image/png")
        assert client.post("/api/jobs", files={"image": png}, data=bad).status_code == 422
