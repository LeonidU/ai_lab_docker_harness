"""Тесты харнесса анализа структуры: всё, что работает без образа.

Разборы выводов (DSSP, fpocket, US-align) и сборка команд клиента проверяются
без контейнера и без тяжёлых зависимостей. Тесты, которым нужны gemmi, scipy
или numpy, помечены skipif — в CI без них они просто не запускаются.

Запуск: pytest -q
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


struct = _load("structure_harness", ROOT / "harness" / "structure.py")
client = _load("structure_image", ROOT / "client" / "structure_image.py")

has_gemmi = importlib.util.find_spec("gemmi") is not None
has_scipy = importlib.util.find_spec("scipy") is not None


# ------------------------------------------------------------------- парсеры

DSSP_SAMPLE = """\
==== Secondary Structure Definition by the program DSSP, NEW VERSION ====
  #  RESIDUE AA STRUCTURE BP1 BP2  ACC     N-H-->O    O-->H-N
    1   10 A M              0   0  180      0, 0.0     2,-0.3
    2   11 A K  H  >  +     0   0   95      1,-0.1     4,-2.1
    3   12 A c  H  > S+     0   0    4      2,-0.2     4,-1.9
    4   13 A V  E     -A   40   0A  12      3,-0.3     5,-0.4
    5   14 A G     >        0   0   70      4,-0.1     3,-1.1
"""


def test_parse_dssp_reads_columns_and_computes_rsa():
    rows = struct.parse_dssp(DSSP_SAMPLE)
    assert [r["resnum"] for r in rows] == [10, 11, 12, 13, 14]
    assert [r["ss"] for r in rows] == [" ", "H", "H", "E", " "]
    assert all(r["chain"] == "A" for r in rows)
    # ACC 95 у лизина при максимуме 236 по Tien 2013
    assert rows[1]["rsa"] == pytest.approx(95 / 236, abs=1e-3)
    # строчная буква аминокислоты у DSSP означает дисульфидный цистеин
    assert rows[2]["disulfide"] is True


def test_parse_dssp_without_header_returns_nothing():
    assert struct.parse_dssp("какой-то чужой текст\nбез таблицы\n") == []


FPOCKET_SAMPLE = """\
Pocket 1 :
	Score : 	0.412
	Druggability Score : 	0.835
	Number of Alpha Spheres : 	82
	Total SASA : 	121.3
	Volume : 	640.2

Pocket 2 :
	Score : 	0.390
	Druggability Score : 	0.102
	Volume : 	210.5
"""


def test_parse_fpocket_sorts_by_druggability():
    pockets = struct.parse_fpocket_info(FPOCKET_SAMPLE)
    assert [p["pocket"] for p in pockets] == [1, 2]
    assert pockets[0]["druggability_score"] == 0.835
    assert pockets[0]["volume"] == 640.2
    assert pockets[0]["number_of_alpha_spheres"] == 82.0


ALIGN_SAMPLE = """\
Name of Structure_1: model.pdb:A
Name of Structure_2: ref.pdb:A
Length of Structure_1: 305 residues
Length of Structure_2: 452 residues

Aligned length= 281, RMSD=   2.35, Seq_ID=n_identical/n_aligned= 0.284
TM-score= 0.81234 (normalized by length of Structure_1: L=305, d0=6.42)
TM-score= 0.57120 (normalized by length of Structure_2: L=452, d0=7.61)
"""


def test_parse_align_takes_both_normalisations():
    parsed = struct.parse_align(ALIGN_SAMPLE)
    assert parsed["tm_score_mobile"] == 0.81234
    assert parsed["tm_score_ref"] == 0.57120
    assert parsed["rmsd"] == 2.35
    assert parsed["aligned_length"] == 281
    assert parsed["seq_identity"] == 0.284


def test_parse_align_on_garbage_gives_empty_scores():
    assert struct.parse_align("foldseek тут ни при чём")["tm_score_mobile"] is None


def test_first_json_skips_leading_noise():
    text = 'warning: что-то\n{"results": [{"area": {"total": 1.5}}]}\nхвост\n'
    assert struct._first_json(text)["results"][0]["area"]["total"] == 1.5


# ------------------------------------------------- неуверенные участки и досье


def test_low_confidence_segments_are_contiguous_and_long_enough():
    per_res = [{"chain": "A", "resnum": i, "plddt": p}
               for i, p in enumerate([95, 90, 60, 55, 50, 88, 40, 92], start=1)]
    segs = struct._segments(per_res, threshold=70.0)
    # 3-5 — кусок из трёх остатков, одиночный 40 короче min_len
    assert [(s["start"], s["end"]) for s in segs] == [(3, 5)]
    assert segs[0]["mean_plddt"] == pytest.approx(55.0, abs=0.01)


def test_summary_warns_about_apo_model():
    dossier = {
        "composition": {"chains": [{"chain": "A", "residues": 305, "sequence": "M" * 305}],
                        "total_residues": 305, "hetero_groups": [],
                        "cofactors_recognised": []},
        "confidence": {"looks_like_plddt": True, "mean": 82.1,
                       "fraction_below_70": 0.21,
                       "low_confidence_segments": [{"chain": "A", "start": 250, "end": 305}]},
    }
    lines = " ".join(struct.summarize(dossier))
    assert "апо-модель" in lines
    assert "250-305" in lines
    assert "pLDDT" in lines


def test_compact_shortens_long_tables_but_keeps_the_rest():
    result = {"status": "ok", "confidence": {"mean": 80.0,
              "per_residue": [{"resnum": i, "plddt": 90} for i in range(300)]},
              "pockets": [{"pocket": 1}, {"pocket": 2}]}
    short = struct.compact(result)
    assert short["status"] == "ok"
    assert short["confidence"]["mean"] == 80.0
    assert short["confidence"]["per_residue"]["count"] == 300
    assert len(short["confidence"]["per_residue"]["first"]) == 3
    # короткие списки остаются как есть
    assert short["pockets"] == [{"pocket": 1}, {"pocket": 2}]
    # и исходник не портится
    assert len(result["confidence"]["per_residue"]) == 300


def test_compact_cuts_a_very_long_sequence():
    short = struct.compact({"sequence": "M" * 9000})
    assert short["sequence"].endswith("символов)")
    assert len(short["sequence"]) < 4100


def test_cli_knows_every_command():
    info = struct.collect_info()
    parser = struct.build_parser()
    for command in info["commands"]:
        assert command in parser.format_help()
    args = parser.parse_args(["describe", "-s", "model.pdb", "--no-pockets"])
    assert (args.command, args.no_pockets, args.name) == ("describe", True, "model")
    hm = parser.parse_args(["homologs", "-s", "m.pdb", "--db", "/databases/pdb"])
    assert hm.db == "/databases/pdb"


def test_expected_atoms_table_is_sane():
    # Глицин без CB, триптофан — самый большой из стандартных остатков.
    assert "CB" not in struct.EXPECTED_ATOMS["GLY"]
    assert len(struct.EXPECTED_ATOMS["TRP"]) == 14
    assert set(struct.MAX_ASA) == set("ACDEFGHIKLMNPQRSTVWY")


# ------------------------------------------------------------------- структура


@pytest.mark.skipif(not has_gemmi, reason="нужен gemmi")
def test_chain_and_plddt_reports_on_mini_pdb(tmp_path):
    pdb = tmp_path / "mini.pdb"
    pdb.write_text(struct.MINI_PDB, encoding="utf-8")
    st = struct.read_structure(pdb)
    comp = struct.chain_report(st)
    assert comp["total_residues"] == 3
    assert comp["chains"][0]["sequence"] == "AGS"
    assert comp["hetero_groups"] == []

    conf = struct.plddt_report(st)
    assert conf["looks_like_plddt"] is True
    assert conf["mean"] == pytest.approx(78.33, abs=0.01)

    fasta = struct.to_fasta(comp, "mini")
    assert fasta.splitlines()[0].startswith(">mini_A")


@pytest.mark.skipif(not has_gemmi, reason="нужен gemmi")
def test_completeness_sees_a_chopped_side_chain(tmp_path):
    pdb = tmp_path / "chopped.pdb"
    # Убираем OG у серина: именно так выглядит обрезанная боковая цепь.
    pdb.write_text("\n".join(ln for ln in struct.MINI_PDB.splitlines()
                             if " OG  SER" not in ln) + "\n", encoding="utf-8")
    report = struct.completeness_report(struct.read_structure(pdb))
    assert report["residues_with_missing_atoms"] == 1
    assert report["details"][0]["missing_atoms"] == ["OG"]
    assert report["details"][0]["backbone_affected"] is False
    assert report["has_hydrogens"] is False


@pytest.mark.skipif(not (has_gemmi and has_scipy), reason="нужны gemmi и scipy")
def test_quick_geometry_finds_a_planted_clash(tmp_path):
    pdb = tmp_path / "clash.pdb"
    # Лишний атом прямо в CB аланина: перекрытие сфер около 1.2 Å.
    extra = ("ATOM     16  OG  SER A  99       0.600  -0.774  -1.199  "
             "1.00 50.00           O")
    pdb.write_text(struct.MINI_PDB.replace("TER", extra + "\nTER"), encoding="utf-8")
    quick = struct.quick_geometry(struct.read_structure(pdb))
    assert quick["clash_count"] >= 1
    assert quick["worst_clashes"][0]["overlap"] > 0.4
    # Разрыв цепи между 3-м и 99-м остатком харнесс тоже обязан заметить.
    assert quick["chain_breaks"]


@pytest.mark.skipif(not (has_gemmi and has_scipy), reason="нужны gemmi и scipy")
def test_hydrogen_bond_is_not_counted_as_a_clash(tmp_path):
    """Пара донор-акцептор на 2.7 Å — водородная связь, а не столкновение."""
    pdb = tmp_path / "hbond.pdb"
    # 2.55 Å от OG серина и подальше от остальных атомов: сферы O и O
    # перекрываются на 0.49 Å, то есть формально это клеш.
    polar = ("ATOM     16  OD1 ASN A  50       8.096   3.230   4.168  "
             "1.00 50.00           O")
    pdb.write_text(struct.MINI_PDB.replace("TER", polar + "\nTER"), encoding="utf-8")
    assert struct.quick_geometry(struct.read_structure(pdb))["clash_count"] == 0

    # Тот же контакт углеродом водородной связью быть не может — это клеш.
    carbon = polar[:13] + "CG  ASN A  50" + polar[26:-1] + "C"
    pdb.write_text(struct.MINI_PDB.replace("TER", carbon + "\nTER"), encoding="utf-8")
    assert struct.quick_geometry(struct.read_structure(pdb))["clash_count"] >= 1


@pytest.mark.skipif(not importlib.util.find_spec("numpy"), reason="нужен numpy")
def test_dihedral_matches_known_angles():
    # Классическая проверка: анти — 180°, син — 0°, перпендикуляр — 90°.
    assert abs(struct._dihedral((1, 1, 0), (1, 0, 0), (0, 0, 0), (0, -1, 0))) == \
        pytest.approx(180.0, abs=0.01)
    assert struct._dihedral((1, 1, 0), (1, 0, 0), (0, 0, 0), (0, 1, 0)) == \
        pytest.approx(0.0, abs=0.01)
    assert abs(struct._dihedral((1, 1, 0), (1, 0, 0), (0, 0, 0), (0, 0, 1))) == \
        pytest.approx(90.0, abs=0.01)


@pytest.mark.skipif(not has_gemmi, reason="нужен gemmi")
def test_bfactors_of_a_crystal_structure_are_not_taken_for_plddt(tmp_path):
    """У кристалла B-факторы внутри остатка разные — это не pLDDT."""
    pdb = tmp_path / "xray.pdb"
    lines, b = [], 11.0
    for line in struct.MINI_PDB.splitlines():
        if line.startswith("ATOM"):
            b += 1.3
            line = line[:60] + f"{b:6.2f}" + line[66:]
        lines.append(line)
    pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    conf = struct.plddt_report(struct.read_structure(pdb))
    assert conf["looks_like_plddt"] is False
    assert "B-фактор" in conf["note"]
    assert "fraction_below_70" not in conf


@pytest.mark.skipif(not has_gemmi, reason="нужен gemmi")
def test_clean_structure_has_no_clashes_and_no_breaks(tmp_path):
    pytest.importorskip("scipy")
    pdb = tmp_path / "mini.pdb"
    pdb.write_text(struct.MINI_PDB, encoding="utf-8")
    quick = struct.quick_geometry(struct.read_structure(pdb))
    assert quick["clash_count"] == 0
    assert quick["chain_breaks"] == []
    assert quick["cis_nonproline"] == []


# --------------------------------------------------------------------- клиент


def test_client_builds_describe_command(tmp_path, monkeypatch):
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        payload = {"status": "ok", "analysis": "describe", "summary": ["ок"]}

        class R:
            returncode = 0
            stdout = "RESULT_JSON=" + json.dumps(payload) + "\n"
            stderr = ""
        return R()

    monkeypatch.setattr(client.subprocess, "run", fake_run)
    image = client.StructureImage(work_dir=tmp_path, user=None,
                                  databases_dir=tmp_path / "db")
    result = image.describe("model.pdb", name="af3")
    assert result["summary"] == ["ок"]
    assert result["host_out_dir"] == str(tmp_path / "analysis" / "af3")
    cmd = captured["cmd"]
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert f"{tmp_path.resolve()}:/work" in cmd
    assert f"{(tmp_path / 'db').resolve()}:/databases:ro" in cmd
    assert "--structure" in cmd and "/work/model.pdb" in cmd
    assert "/work/analysis/af3" in cmd


def test_client_prefers_the_full_result_file_over_stdout(tmp_path, monkeypatch):
    """В stdout копия укороченная, поэтому файл на диске важнее."""
    out = tmp_path / "analysis" / "af3"
    out.mkdir(parents=True)
    full = {"status": "ok", "analysis": "describe",
            "confidence": {"per_residue": [{"resnum": i} for i in range(300)]}}
    (out / "result.json").write_text(json.dumps(full), encoding="utf-8")
    short = struct.compact(full)

    class R:
        returncode = 0
        stdout = "RESULT_JSON=" + json.dumps(short) + "\n"
        stderr = ""

    monkeypatch.setattr(client.subprocess, "run", lambda cmd, **kw: R())
    image = client.StructureImage(work_dir=tmp_path, user=None)
    result = image.describe("model.pdb", name="af3")
    assert len(result["confidence"]["per_residue"]) == 300


def test_client_reports_error_status(tmp_path, monkeypatch):
    payload = {"status": "error", "analysis": "pockets", "error": "fpocket упал"}

    class R:
        returncode = 1
        stdout = "RESULT_JSON=" + json.dumps(payload) + "\n"
        stderr = ""

    monkeypatch.setattr(client.subprocess, "run", lambda cmd, **kw: R())
    image = client.StructureImage(work_dir=tmp_path, user=None)
    with pytest.raises(client.StructureImageError, match="fpocket упал"):
        image.pockets("model.pdb")


def test_client_refuses_path_outside_work_dir(tmp_path):
    image = client.StructureImage(work_dir=tmp_path, user=None)
    with pytest.raises(client.StructureImageError, match="вне рабочей папки"):
        image._in_work("/etc/passwd")


def test_client_needs_databases_for_homologs(tmp_path):
    image = client.StructureImage(work_dir=tmp_path, user=None)
    with pytest.raises(client.StructureImageError, match="базами Foldseek"):
        image.homologs("model.pdb")
