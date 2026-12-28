"""Тесты на части харнесса и клиента, которые работают без образа и без GPU.

Запуск: pytest -q (нужны pytest и rdkit не нужен — эти функции на нём не завязаны).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dock = _load("dock_harness", ROOT / "harness" / "dock.py")
client = _load("docking_image", ROOT / "client" / "docking_image.py")


# ------------------------------------------------------------------- харнесс


def test_parser_knows_every_engine():
    parser = dock.build_parser()
    args = parser.parse_args(["vina", "-r", "r.pdb", "-l", "CCO",
                              "--center", "1", "2", "3", "--size", "20", "20", "20"])
    assert (args.command, args.center, args.size) == ("vina", [1.0, 2.0, 3.0], [20.0, 20.0, 20.0])
    assert dock.build_parser().parse_args(["diffdock", "-r", "r.pdb", "-l", "CCO"]).samples == 10
    npx = dock.build_parser().parse_args(["neuralplexer", "-r", "r.pdb", "-l", "l.sdf"])
    assert (npx.samples, npx.chunk_size, npx.num_steps) == (16, 4, 40)
    assert set(dock.ENGINES) == {"vina", "pandadock", "diffdock", "neuralplexer"}


def test_engines_come_from_the_image(monkeypatch):
    monkeypatch.setenv("DOCK_ENGINES", "vina,pandadock")
    assert dock.available_engines() == ["vina", "pandadock"]
    monkeypatch.setenv("DOCK_ENGINES", "neuralplexer")
    assert dock.available_engines() == ["neuralplexer"]
    # пустая или мусорная переменная не должна отключать всё разом
    monkeypatch.setenv("DOCK_ENGINES", "")
    assert set(dock.available_engines()) == set(dock.ENGINES)


def test_engine_from_another_image_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCK_ENGINES", "vina,pandadock")
    receptor = tmp_path / "rec.pdb"
    receptor.write_text("ATOM\n")
    out = tmp_path / "out"
    assert dock.main(["diffdock", "-r", str(receptor), "-l", "CCO",
                      "--out", str(out), "--device", "cpu"]) == 1
    result = json.loads((out / "result.json").read_text())
    assert "нет в этом образе" in result["error"]


def test_neuralplexer_without_checkpoint_points_at_zenodo(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCK_ENGINES", "neuralplexer")
    receptor = tmp_path / "rec.pdb"
    receptor.write_text("ATOM\n")
    out = tmp_path / "out"
    assert dock.main(["neuralplexer", "-r", str(receptor), "-l", "CCO",
                      "--out", str(out), "--device", "cpu",
                      "--checkpoint", str(tmp_path / "нет.ckpt")]) == 1
    error = json.loads((out / "result.json").read_text())["error"]
    assert "zenodo" in error.lower() and "CC BY-NC-SA" in error


def test_coords_from_pdb_and_sdf(tmp_path):
    pdb = tmp_path / "lig.pdb"
    pdb.write_text(
        "HETATM    1  C   LIG A   1       1.000   2.000   3.000  1.00  0.00           C\n"
        "HETATM    2  O   LIG A   1       5.000   6.000   7.000  1.00  0.00           O\n"
        "END\n")
    assert dock._coords(pdb) == [(1.0, 2.0, 3.0), (5.0, 6.0, 7.0)]

    sdf = tmp_path / "lig.sdf"
    sdf.write_text(
        "lig\n  made by test\n\n"
        "  2  1  0  0  0  0  0  0  0  0999 V2000\n"
        "    1.0000    2.0000    3.0000 C   0  0\n"
        "    5.0000    6.0000    7.0000 O   0  0\n"
        "  1  2  1  0\nM  END\n$$$$\n")
    assert dock._coords(sdf) == [(1.0, 2.0, 3.0), (5.0, 6.0, 7.0)]


def test_autobox_wraps_reference_ligand_with_padding(tmp_path):
    ref = tmp_path / "ref.pdb"
    ref.write_text(
        "HETATM    1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  O   LIG A   1       4.000   6.000   8.000  1.00  0.00           O\n")
    args = dock.build_parser().parse_args(
        ["vina", "-r", "r.pdb", "-l", "CCO", "--autobox-ligand", str(ref), "--autobox-pad", "3"])
    with (tmp_path / "log").open("w") as log:
        center, size = dock.box_from_args(args, log)
    assert center == [2.0, 3.0, 4.0]
    assert size == [10.0, 12.0, 14.0]


def test_box_is_required(tmp_path):
    args = dock.build_parser().parse_args(["vina", "-r", "r.pdb", "-l", "CCO"])
    with (tmp_path / "log").open("w") as log:
        with pytest.raises(dock.DockError, match="нужен бокс"):
            dock.box_from_args(args, log)


@pytest.mark.parametrize(
    "requested,engine,gpu,expected",
    [
        ("cpu", "diffdock", {"available": True, "free_gb": 8.0}, "cpu"),
        ("auto", "vina", {"available": False, "reason": "нет карты"}, "cpu"),
        ("auto", "pandadock", {"available": True, "free_gb": 7.0}, "cuda"),
        # мало памяти: pandadock уходит на CPU, diffdock всё равно пробует GPU,
        # потому что на CPU он считает часами
        ("auto", "pandadock", {"available": True, "free_gb": 0.5}, "cpu"),
        ("auto", "diffdock", {"available": True, "free_gb": 0.5}, "cuda"),
        ("auto", "neuralplexer", {"available": True, "free_gb": 0.5}, "cuda"),
    ],
)
def test_pick_device(requested, engine, gpu, expected):
    assert dock.pick_device(requested, engine, gpu) == expected


def test_pick_device_refuses_explicit_cuda_without_gpu():
    with pytest.raises(dock.DockError, match="GPU не виден"):
        dock.pick_device("cuda", "diffdock", {"available": False, "reason": "нет карты"})


def test_vram_warning_mentions_vast(capsys):
    dock.pick_device("auto", "diffdock", {"available": True, "free_gb": 1.0})
    assert "vast.ai" in capsys.readouterr().err


def test_failed_run_still_writes_result_json(tmp_path, capsys):
    out = tmp_path / "out"
    code = dock.main(["vina", "-r", str(tmp_path / "нет.pdb"), "-l", "CCO",
                      "--out", str(out), "--center", "0", "0", "0",
                      "--size", "20", "20", "20", "--device", "cpu"])
    assert code == 1
    result = json.loads((out / "result.json").read_text())
    assert result["status"] == "error" and "нет файла рецептора" in result["error"]
    assert "RESULT_JSON=" in capsys.readouterr().out


# -------------------------------------------------------------------- клиент


class _FakeDocker:
    """Подменяет subprocess.run: запоминает команду и отдаёт готовый результат."""

    def __init__(self, result: dict):
        self.result = result
        self.cmd: list[str] = []

    def __call__(self, cmd, **kwargs):
        self.cmd = cmd

        class Proc:
            returncode = 0
            stdout = "RESULT_JSON=" + json.dumps(self.result)
            stderr = ""

        return Proc()


def test_client_builds_docker_run(tmp_path, monkeypatch):
    fake = _FakeDocker({"status": "ok", "engine": "vina", "poses": [{"rank": 1, "score": -8.4}]})
    monkeypatch.setattr(client.subprocess, "run", fake)
    image = client.DockingImage(work_dir=tmp_path, image="ai-lab-dock:test")
    (tmp_path / "rec.pdb").write_text("ATOM\n")

    res = image.vina(receptor="rec.pdb", ligand="CCO", center=(1, 2, 3), size=(20, 20, 20))

    assert res["poses"][0]["score"] == -8.4
    assert res["host_out_dir"].endswith("results/complex")
    cmd = " ".join(fake.cmd)
    assert f"{tmp_path.resolve()}:/work" in cmd
    assert "--gpus all" in cmd
    assert "/work/rec.pdb" in cmd and "--ligand CCO" in cmd
    assert "--center 1 2 3 --size 20 20 20" in cmd


def test_client_translates_absolute_paths_and_rejects_outsiders(tmp_path, monkeypatch):
    fake = _FakeDocker({"status": "ok", "engine": "diffdock", "poses": []})
    monkeypatch.setattr(client.subprocess, "run", fake)
    image = client.DockingImage(work_dir=tmp_path, gpus=None)
    (tmp_path / "rec.pdb").write_text("ATOM\n")

    image.diffdock(receptor=str(tmp_path / "rec.pdb"), ligand="CCO")
    assert "/work/rec.pdb" in " ".join(fake.cmd)
    assert "--gpus" not in fake.cmd

    with pytest.raises(client.DockingImageError, match="вне рабочей папки"):
        image.diffdock(receptor="/etc/hosts", ligand="CCO")


def test_client_sends_each_engine_to_its_own_image(tmp_path, monkeypatch):
    fake = _FakeDocker({"status": "ok", "engine": "neuralplexer", "poses": []})
    monkeypatch.setattr(client.subprocess, "run", fake)
    models = tmp_path / "models"
    models.mkdir()
    image = client.DockingImage(work_dir=tmp_path, image="dock:t", diffdock_image="dd:t",
                                neuralplexer_image="npx:t", neuralplexer_models=models)
    (tmp_path / "rec.pdb").write_text("ATOM\n")

    image.neuralplexer(receptor="rec.pdb", ligand="CCO", samples=4, chunk_size=2)
    cmd = " ".join(fake.cmd)
    assert "npx:t" in cmd and "dock:t" not in cmd
    assert f"{models.resolve()}:/opt/neuralplexer/models:ro" in cmd
    assert "--samples 4 --chunk-size 2" in cmd

    image.diffdock(receptor="rec.pdb", ligand="CCO")
    assert "dd:t" in " ".join(fake.cmd)
    # веса NeuralPLexer монтируются только в его образ
    assert "/opt/neuralplexer/models" not in " ".join(fake.cmd)

    image.vina(receptor="rec.pdb", ligand="CCO", center=(0, 0, 0), size=(1, 1, 1))
    assert "dock:t" in " ".join(fake.cmd)


def test_client_raises_on_engine_error(tmp_path, monkeypatch):
    monkeypatch.setattr(client.subprocess, "run",
                        _FakeDocker({"status": "error", "engine": "vina",
                                     "error": "бокс пустой"}))
    image = client.DockingImage(work_dir=tmp_path)
    (tmp_path / "rec.pdb").write_text("ATOM\n")
    with pytest.raises(client.DockingImageError, match="бокс пустой"):
        image.vina(receptor="rec.pdb", ligand="CCO", center=(0, 0, 0), size=(1, 1, 1))
