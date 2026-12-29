#!/usr/bin/env python3
"""Харнесс образа анализа структуры: один вход для DSSP, SASA, карманов,
геометрии, выравнивания и поиска гомологов по структуре.

Зачем он есть. Прежде чем строить гипотезы о том, как чинить конформацию
модели, нужно собрать о ней факты: что это за белок, из чего он состоит, где
доверие модели проваливается, какая у остатков вторичная структура и
доступность, есть ли карманы, нет ли разрывов цепи и клешей. Каждый
инструмент считает это по-своему и выдаёт свой формат; artificial_lab не
должен про это знать. Он запускает контейнер и получает один и тот же JSON.

    struct info
    struct selftest
    struct describe  -s model.pdb               # полное досье (всё сразу)
    struct seq       -s model.pdb               # последовательности и состав
    struct dssp      -s model.pdb               # вторичная структура и ACC/RSA
    struct sasa      -s model.pdb               # площадь поверхности
    struct pockets   -s model.pdb               # полости fpocket
    struct geometry  -s model.pdb               # клеши, разрывы, Рамачандран
    struct align     --ref ref.pdb -s model.pdb # TM-score и RMSD
    struct homologs  -s model.pdb --db /databases/pdb

Контракт по файлам тот же, что у образа докинга: всё, что нужно прогону,
лежит под /work. Результат — <out>/result.json, он же печатается в stdout
последней строкой с префиксом RESULT_JSON=. Полный лог — <out>/struct.log.

Коды возврата: 0 — успех, 1 — ошибка разбора или инструмента, 2 — неверные
аргументы. При любом исходе result.json пишется.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(os.environ.get("STRUCT_WORK", "/work"))
DB_DIR = Path(os.environ.get("FOLDSEEK_DB_DIR", "/databases"))

# Теоретическая максимальная доступность остатка, Tien et al. 2013
# (PLoS ONE 8:e80635). Нужна, чтобы из абсолютного ACC от DSSP получить RSA.
MAX_ASA = {
    "A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "E": 223, "Q": 225,
    "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 240,
    "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174,
}

# Тяжёлые атомы, которые обязаны быть у каждого стандартного остатка.
# По ним считается целостность боковых цепей: AlphaFold всегда отдаёт полный
# набор, а вот после ручных правок и чужих упаковщиков атомы пропадают.
EXPECTED_ATOMS = {
    "ALA": "N CA C O CB",
    "ARG": "N CA C O CB CG CD NE CZ NH1 NH2",
    "ASN": "N CA C O CB CG OD1 ND2",
    "ASP": "N CA C O CB CG OD1 OD2",
    "CYS": "N CA C O CB SG",
    "GLN": "N CA C O CB CG CD OE1 NE2",
    "GLU": "N CA C O CB CG CD OE1 OE2",
    "GLY": "N CA C O",
    "HIS": "N CA C O CB CG ND1 CD2 CE1 NE2",
    "ILE": "N CA C O CB CG1 CG2 CD1",
    "LEU": "N CA C O CB CG CD1 CD2",
    "LYS": "N CA C O CB CG CD CE NZ",
    "MET": "N CA C O CB CG SD CE",
    "PHE": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ",
    "PRO": "N CA C O CB CG CD",
    "SER": "N CA C O CB OG",
    "THR": "N CA C O CB OG1 CG2",
    "TRP": "N CA C O CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2",
    "TYR": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH",
    "VAL": "N CA C O CB CG1 CG2",
}
EXPECTED_ATOMS = {k: set(v.split()) for k, v in EXPECTED_ATOMS.items()}

# Ван-дер-ваальсовы радиусы для быстрой проверки контактов.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90,
       "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "H": 1.20}

# Кофакторы и металлы, которые стоит заметить в файле и упомянуть в досье.
# Пустая строка — название подставляется из таблицы химических компонентов PDB.
COFACTORS = {
    "HEM": "гем b", "HEC": "гем c", "HEB": "гем b", "HAS": "гем as",
    "FAD": "FAD", "FMN": "FMN", "NAD": "NAD", "NAI": "NADH", "NAP": "NADP",
    "NDP": "NADPH", "SAM": "S-аденозилметионин", "SAH": "S-аденозилгомоцистеин",
    "PLP": "пиридоксальфосфат", "TPP": "тиаминпирофосфат", "TDP": "тиаминдифосфат",
    "COA": "кофермент A", "ACO": "ацетил-CoA", "ATP": "ATP", "ADP": "ADP",
    "GTP": "GTP", "GDP": "GDP", "BTN": "биотин", "COB": "кобаламин",
    "CLA": "хлорофилл a", "PQQ": "PQQ", "MGD": "молибдоптерин",
    "F43": "кофактор F430", "SF4": "кластер 4Fe-4S", "FES": "кластер 2Fe-2S",
    "FE": "ион Fe", "FE2": "ион Fe(II)", "ZN": "ион Zn", "MG": "ион Mg",
    "MN": "ион Mn", "CU": "ион Cu", "CU1": "ион Cu(I)", "CA": "ион Ca",
    "NA": "ион Na", "K": "ион K", "NI": "ион Ni", "CO": "ион Co",
    "MO": "ион Mo", "CD": "ион Cd", "HG": "ион Hg",
}
IGNORED_HET = {"HOH", "WAT", "DOD"}


class StructError(RuntimeError):
    """Ошибка, о которой осмысленно рассказать вызывающей стороне."""


# --------------------------------------------------------------------- утилиты


def log_open(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    return (out / "struct.log").open("a", encoding="utf-8")


def run(cmd: list[str], log, cwd: Path | None = None, check: bool = True,
        timeout: float | None = None) -> str:
    """Запустить команду, сложить вывод в лог и вернуть его же текстом."""
    log.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
    log.flush()
    proc = subprocess.run(
        cmd, cwd=str(cwd) if cwd else None, timeout=timeout,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    log.write(proc.stdout or "")
    log.flush()
    if check and proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").strip().splitlines()[-20:])
        raise StructError(f"команда вернула {proc.returncode}: {' '.join(cmd[:2])}…\n{tail}")
    return proc.stdout or ""


def tool_version(name: str, args: list[str], pattern: str | None = None) -> str:
    """Версия инструмента одной строкой; `нет` — если бинарника нет в PATH."""
    if shutil.which(name) is None:
        return "нет"
    try:
        r = subprocess.run([name, *args], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=120)
    except Exception as e:  # pragma: no cover
        return f"ошибка: {e}"
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    if pattern:
        for ln in lines:
            if pattern.lower() in ln.lower():
                return ln
    return lines[0] if lines else "?"


def as_pdb(path: Path, workdir: Path, log) -> Path:
    """Привести вход к обычному .pdb: инструменты вроде fpocket mmCIF не едят."""
    if path.suffix.lower() == ".gz":
        plain = workdir / path.name[:-3]
        with gzip.open(path, "rb") as src, plain.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        path = plain
    if path.suffix.lower() in {".pdb", ".ent"}:
        return path
    out = workdir / (path.stem + ".pdb")
    run(["gemmi", "convert", str(path), str(out)], log)
    return out


def read_structure(path: Path):
    """gemmi.Structure первой модели, без воды и без альтернативных локаций."""
    import gemmi

    try:
        st = gemmi.read_structure(str(path))
    except Exception as e:
        raise StructError(f"gemmi не разобрал {path.name}: {e}") from e
    if len(st) == 0:
        raise StructError(f"в {path.name} нет ни одной модели")
    st.setup_entities()
    st.remove_alternative_conformations()
    return st


def one_letter(resname: str) -> str:
    import gemmi

    info = gemmi.find_tabulated_residue(resname)
    if info is None or not info.is_amino_acid():
        return ""
    code = info.one_letter_code.upper()
    return code if code.isalpha() else "X"


# ---------------------------------------------------------------- состав и pLDDT


def chain_report(st) -> dict:
    """Цепи, последовательности, гетерогруппы, кофакторы — основа досье."""
    model = st[0]
    chains, hetero, waters = [], {}, 0
    for chain in model:
        seq, residues, nonstandard = [], 0, []
        for res in chain:
            name = res.name
            if name in IGNORED_HET:
                waters += 1
                continue
            code = one_letter(name)
            if code:
                residues += 1
                seq.append(code)
                if name not in EXPECTED_ATOMS:
                    nonstandard.append(f"{name}{res.seqid.num}")
            else:
                hetero[name] = hetero.get(name, 0) + 1
        if residues == 0:
            continue
        numbers = [r.seqid.num for r in chain if one_letter(r.name)]
        chains.append({
            "chain": chain.name,
            "residues": residues,
            "first_resnum": min(numbers) if numbers else None,
            "last_resnum": max(numbers) if numbers else None,
            "sequence": "".join(seq),
            "nonstandard_residues": nonstandard[:50],
        })
    cofactors = [{"resname": k, "copies": v, "known_as": COFACTORS.get(k)}
                 for k, v in sorted(hetero.items())]
    return {
        "chains": chains,
        "total_residues": sum(c["residues"] for c in chains),
        "hetero_groups": cofactors,
        "cofactors_recognised": [c for c in cofactors if c["known_as"]],
        "waters": waters,
        "models_in_file": len(st),
    }


def plddt_report(st, low: float = 70.0, very_low: float = 50.0) -> dict:
    """pLDDT из B-факторов: AlphaFold кладёт его именно туда.

    Отличить pLDDT от настоящего B-фактора можно по двум признакам: pLDDT
    всегда лежит в 0..100 и одинаков у всех атомов остатка, потому что
    считается на остаток. Если файл на это не похож, честно говорим, что перед
    нами B-фактор, и не делаем вид, будто знаем доверие модели.
    """
    per_res, values = [], []
    for chain in st[0]:
        for res in chain:
            if not one_letter(res.name):
                continue
            bs = [a.b_iso for a in res]
            if not bs:
                continue
            mean_b = sum(bs) / len(bs)
            ca = next((a.b_iso for a in res if a.name == "CA"), mean_b)
            per_res.append({"chain": chain.name, "resnum": res.seqid.num,
                            "resname": res.name, "plddt": round(ca, 2),
                            "mean_b": round(mean_b, 2)})
            values.append(ca)
    if not values:
        return {"looks_like_plddt": False, "reason": "в файле нет B-факторов"}
    # Главный признак: у AlphaFold все атомы остатка несут одно и то же
    # значение (pLDDT считается на остаток), а у кристаллической структуры
    # B-факторы атомов внутри остатка разные. Одного диапазона 0..100 мало:
    # у структуры высокого разрешения B-факторы тоже бывают меньше 100.
    uniform = sum(1 for r in per_res if abs(r["plddt"] - r["mean_b"]) < 0.01) / len(per_res)
    looks = max(values) <= 100.0 and min(values) >= 0.0 and uniform > 0.9
    report = {
        "looks_like_plddt": looks,
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "mean": round(sum(values) / len(values), 2),
        "median": round(sorted(values)[len(values) // 2], 2),
        "per_residue": per_res,
    }
    if not looks:
        report["uniform_within_residue"] = round(uniform, 3)
        report["note"] = (
            "это похоже на обычный B-фактор, а не на pLDDT: "
            + ("значения выходят за 0..100" if max(values) > 100 or min(values) < 0
               else f"внутри остатка B-факторы атомов разные "
                    f"(совпадают лишь у {round(uniform * 100)}% остатков)"))
        return report
    report["fraction_below_70"] = round(sum(v < low for v in values) / len(values), 3)
    report["fraction_below_50"] = round(sum(v < very_low for v in values) / len(values), 3)
    report["low_confidence_segments"] = _segments(per_res, low)
    return report


def _segments(per_res: list[dict], threshold: float, min_len: int = 3) -> list[dict]:
    """Непрерывные куски, где pLDDT ниже порога: их и надо чинить в первую очередь."""
    out, start, prev = [], None, None
    for item in per_res + [None]:
        low = item is not None and item["plddt"] < threshold
        broken = (item is None or prev is None or item["chain"] != prev["chain"]
                  or item["resnum"] != prev["resnum"] + 1)
        if start is not None and (not low or broken):
            length = prev["resnum"] - start["resnum"] + 1
            if length >= min_len:
                out.append({"chain": start["chain"], "start": start["resnum"],
                            "end": prev["resnum"], "length": length,
                            "mean_plddt": start["_mean"]})
            start = None
        if low and start is None:
            start = dict(item)
            start["_mean"] = item["plddt"]
            start["_n"] = 1
        elif low and start is not None:
            start["_mean"] = round((start["_mean"] * start["_n"] + item["plddt"])
                                   / (start["_n"] + 1), 2)
            start["_n"] += 1
        prev = item
    return out


def completeness_report(st) -> dict:
    """Чего не хватает в остатках: пропущенные тяжёлые атомы боковых цепей."""
    missing, truncated = [], 0
    for chain in st[0]:
        for res in chain:
            expected = EXPECTED_ATOMS.get(res.name)
            if not expected:
                continue
            present = {a.name for a in res if a.element.name != "H"}
            gap = sorted(expected - present)
            if gap:
                truncated += 1
                missing.append({"chain": chain.name, "resnum": res.seqid.num,
                                "resname": res.name, "missing_atoms": gap,
                                "backbone_affected": bool(set(gap) & {"N", "CA", "C", "O"})})
    return {"residues_with_missing_atoms": truncated, "details": missing[:200],
            "has_hydrogens": any(a.element.name == "H" for ch in st[0] for r in ch for a in r)}


# --------------------------------------------------------------------- DSSP


def dssp_report(pdb: Path, out: Path, log) -> dict:
    """Вторичная структура и доступность от mkdssp 4.

    mkdssp иногда спотыкается о PDB без нормальной шапки — тогда переводим
    файл в mmCIF через gemmi и пробуем ещё раз. Разбираем выход сами: формат
    DSSP с фиксированными колонками не менялся десятилетиями, а парсер
    Biopython тянет за собой свои представления о версиях.
    """
    dssp_file = out / "model.dssp"
    try:
        run(["mkdssp", "--output-format", "dssp", str(pdb), str(dssp_file)], log)
    except StructError as first:
        log.write(f"mkdssp не взял PDB ({first}); пробую через mmCIF\n")
        cif = out / "model.cif"
        run(["gemmi", "convert", str(pdb), str(cif)], log)
        run(["mkdssp", "--output-format", "dssp", str(cif), str(dssp_file)], log)
    per_res = parse_dssp(dssp_file.read_text(errors="ignore"))
    if not per_res:
        raise StructError("mkdssp отработал, но в выходе нет ни одного остатка")
    counts: dict[str, int] = {}
    for r in per_res:
        counts[r["ss"]] = counts.get(r["ss"], 0) + 1
    n = len(per_res)
    helix = sum(counts.get(k, 0) for k in "HGI")
    sheet = sum(counts.get(k, 0) for k in "EB")
    write_table(per_res, out / "dssp_per_residue.tsv")
    buried = [r for r in per_res if r["rsa"] is not None and r["rsa"] < 0.20]
    exposed = [r for r in per_res if r["rsa"] is not None and r["rsa"] > 0.50]
    return {
        "residues": n,
        "per_residue": per_res,
        "ss_counts": counts,
        "ss_fractions": {
            "helix": round(helix / n, 3),
            "sheet": round(sheet / n, 3),
            "coil": round((n - helix - sheet) / n, 3),
        },
        "ss_string": "".join(r["ss"] if r["ss"] != " " else "-" for r in per_res),
        "buried_residues": len(buried),
        "exposed_residues": len(exposed),
        "dssp_file": dssp_file.name,
        "per_residue_table": "dssp_per_residue.tsv",
    }


def parse_dssp(text: str) -> list[dict]:
    """Разбор .dssp: после строки с '  #  RESIDUE' идут остатки по колонкам."""
    lines = text.splitlines()
    start = next((i + 1 for i, ln in enumerate(lines) if ln.startswith("  #  RESIDUE")), None)
    if start is None:
        return []
    out = []
    for ln in lines[start:]:
        if len(ln) < 38 or ln[13] == "!":  # '!' — разрыв цепи
            continue
        try:
            resnum = int(ln[5:10])
            acc = float(ln[34:38])
        except ValueError:
            continue
        aa = ln[13]
        rsa = None
        max_asa = MAX_ASA.get(aa.upper())
        if max_asa:
            rsa = round(acc / max_asa, 3)
        out.append({
            "chain": ln[11].strip() or "A",
            "resnum": resnum,
            "aa": aa,
            "ss": ln[16],
            "acc": acc,
            "rsa": rsa,
            # Для цистеинов DSSP пишет в колонку аминокислоты строчную букву —
            # это признак дисульфида, полезно для разговора о кофакторах.
            "disulfide": aa.islower(),
        })
    return out


# --------------------------------------------------------------------- SASA


def sasa_report(pdb: Path, out: Path, log, hetatm: bool = True) -> dict:
    """Площадь поверхности от FreeSASA: всего, по классам, по цепям."""
    cmd = ["freesasa", str(pdb), "--format=json", "--chain-groups=separate"]
    if hetatm:
        cmd.append("--hetatm")
    text = run(cmd, log, check=False)
    data = _first_json(text)
    if data is None:  # старая сборка без --format=json
        log.write("freesasa не отдал JSON, беру обычный вывод\n")
        plain = run(["freesasa", str(pdb)] + (["--hetatm"] if hetatm else []), log)
        return {"raw": plain.strip().splitlines()[-25:]}
    results = data.get("results", [])
    chains = []
    for res in results:
        for struct in res.get("structure", []):
            chains.append({
                "chains": struct.get("chain-label") or struct.get("chains"),
                "total": round(struct.get("area", {}).get("total", 0.0), 1),
                "polar": round(struct.get("area", {}).get("polar", 0.0), 1),
                "apolar": round(struct.get("area", {}).get("apolar", 0.0), 1),
            })
    whole = chains[0] if chains else {}
    (out / "sasa.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    return {"total_sasa": whole.get("total"), "polar_sasa": whole.get("polar"),
            "apolar_sasa": whole.get("apolar"), "per_group": chains,
            "files": {"sasa_json": "sasa.json"}}


def compact(value, limit: int = 20):
    """Укоротить длинные таблицы для stdout.

    В result.json на диске лежит всё: и pLDDT по каждому остатку, и строки
    DSSP, и все хиты Foldseek. Но та же простыня в stdout попадает прямиком в
    контекст агента и занимает там десятки тысяч токенов без всякой пользы.
    Поэтому в stdout длинные списки заменяются на счётчик и первые элементы, а
    за подробностями вызывающая сторона идёт в result.json.
    """
    if isinstance(value, dict):
        return {k: compact(v, limit) for k, v in value.items()}
    if isinstance(value, list) and len(value) > limit:
        return {"_truncated": True, "count": len(value),
                "first": [compact(v, limit) for v in value[:3]],
                "see": "result.json"}
    if isinstance(value, list):
        return [compact(v, limit) for v in value]
    if isinstance(value, str) and len(value) > 4000:
        return value[:4000] + f"… (обрезано, всего {len(value)} символов)"
    return value


def write_table(rows: list[dict], path: Path) -> None:
    """Табличка TSV рядом с result.json: по ней удобно смотреть глазами."""
    if not rows:
        return
    import csv

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _first_json(text: str):
    """Выдрать первый JSON-объект из вывода, в котором могут быть и чужие строки."""
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    start = None
    return None


# ------------------------------------------------------------------- карманы


def pockets_report(pdb: Path, out: Path, log, min_score: float = 0.0,
                   top: int = 10) -> dict:
    """Полости по fpocket: ранг, объём, оценки и остатки, выстилающие карман.

    fpocket кладёт результат рядом с входным файлом, поэтому входной PDB
    сначала копируем в папку результата.
    """
    work = out / "fpocket"
    work.mkdir(parents=True, exist_ok=True)
    local = work / "model.pdb"
    shutil.copy(pdb, local)
    run(["fpocket", "-f", str(local)], log, cwd=work)
    info = work / "model_out" / "model_info.txt"
    if not info.exists():
        raise StructError(f"fpocket не оставил {info}")
    pockets = parse_fpocket_info(info.read_text(errors="ignore"))
    pocket_dir = work / "model_out" / "pockets"
    for p in pockets:
        atm = pocket_dir / f"pocket{p['pocket']}_atm.pdb"
        p["residues"] = _pocket_residues(atm) if atm.exists() else []
        p["file"] = str(atm.relative_to(out)) if atm.exists() else None
    pockets = [p for p in pockets if (p.get("druggability_score") or 0) >= min_score]
    return {
        "pockets_found": len(pockets),
        "pockets": pockets[:top],
        "files": {"fpocket_dir": str((work / "model_out").relative_to(out))},
    }


def parse_fpocket_info(text: str) -> list[dict]:
    """Разбор model_info.txt: блоки `Pocket N :` с парами `ключ : значение`."""
    pockets, current = [], None
    for raw in text.splitlines():
        line = raw.strip()
        if line.lower().startswith("pocket") and line.endswith(":"):
            current = {"pocket": int("".join(ch for ch in line if ch.isdigit()))}
            pockets.append(current)
            continue
        if current is None or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower().replace(" ", "_").replace("-", "_")
        try:
            current[key] = float(value.strip())
        except ValueError:
            current[key] = value.strip()
    # Приводим названия к тем, которые ждёт вызывающая сторона.
    for p in pockets:
        p.setdefault("druggability_score", p.get("druggability_score"))
        p["score"] = p.get("score")
        p["volume"] = p.get("volume") or p.get("pocket_volume_monte_carlo")
    pockets.sort(key=lambda p: -(p.get("druggability_score") or p.get("score") or 0))
    return pockets


def _pocket_residues(atm_pdb: Path) -> list[str]:
    seen = []
    for line in atm_pdb.read_text(errors="ignore").splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) > 26:
            tag = f"{line[17:20].strip()}{line[22:26].strip()}{line[21].strip()}"
            if tag not in seen:
                seen.append(tag)
    return seen


# ------------------------------------------------------------------ геометрия


def geometry_report(pdb: Path, out: Path, log, with_molprobity: bool = True) -> dict:
    """Геометрия: быстрые проверки всегда, MolProbity — если собран cctbx."""
    st = read_structure(pdb)
    report = {"quick": quick_geometry(st), "completeness": completeness_report(st)}
    if with_molprobity:
        report["molprobity"] = molprobity(pdb, log)
    return report


def quick_geometry(st) -> dict:
    """Клеши, разрывы цепи и цис-пептиды — без внешних программ.

    Клешем считаем перекрытие ван-дер-ваальсовых сфер больше 0.4 Å, как это
    принято в MolProbity. Соседей по цепи и атомы одного остатка не считаем:
    там перекрытие нормально.
    """
    import numpy as np
    from scipy.spatial import cKDTree

    coords, meta = [], []
    for ci, chain in enumerate(st[0]):
        for ri, res in enumerate(chain):
            if res.name in IGNORED_HET:
                continue
            for atom in res:
                if atom.element.name == "H":
                    continue
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                element = atom.element.name.upper()
                meta.append((ci, res.seqid.num, res.name, atom.name,
                             VDW.get(element, 1.7), chain.name, element))
    if not coords:
        raise StructError("в структуре нет тяжёлых атомов")
    xyz = np.asarray(coords)
    tree = cKDTree(xyz)
    clashes = []
    for i, j in tree.query_pairs(r=4.0):
        ci, ni, rni, ai, vi, chi, ei = meta[i]
        cj, nj, rnj, aj, vj, chj, ej = meta[j]
        if ci == cj and abs(ni - nj) <= 1:
            continue  # один остаток или соседи по цепи
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        overlap = vi + vj - d
        if overlap > 0.4:
            # Дисульфиды и координация металла — не клеши.
            if {ai, aj} == {"SG", "SG"} or rni in COFACTORS or rnj in COFACTORS:
                continue
            # И водородная связь — тоже не клеш. Пара доноров/акцепторов
            # (N, O, S) на 2.4-3.2 Å — это нормальная связь, а не столкновение;
            # MolProbity отличает их по водородам, у нас водородов нет, поэтому
            # для полярных пар порог отдельный.
            if ei in {"N", "O", "S"} and ej in {"N", "O", "S"} and d > 2.3:
                continue
            clashes.append({"a": f"{chi}/{rni}{ni}/{ai}", "b": f"{chj}/{rnj}{nj}/{aj}",
                            "distance": round(d, 2), "overlap": round(overlap, 2)})
    clashes.sort(key=lambda c: -c["overlap"])

    breaks, cis, omegas = [], [], []
    for chain in st[0]:
        residues = [r for r in chain if one_letter(r.name)]
        for prev, cur in zip(residues, residues[1:]):
            c_prev = next((a for a in prev if a.name == "C"), None)
            n_cur = next((a for a in cur if a.name == "N"), None)
            ca_prev = next((a for a in prev if a.name == "CA"), None)
            ca_cur = next((a for a in cur if a.name == "CA"), None)
            # Расстояние C–N измеримо не всегда: у обрезанного остатка может не
            # быть ни C, ни N. Дырку в нумерации это не отменяет — она сама по
            # себе разрыв.
            d = c_prev.pos.dist(n_cur.pos) if (c_prev and n_cur) else None
            if cur.seqid.num != prev.seqid.num + 1 or (d is not None and d > 1.8):
                breaks.append({"chain": chain.name, "after_resnum": prev.seqid.num,
                               "before_resnum": cur.seqid.num,
                               "c_n_distance": round(d, 2) if d is not None else None})
                continue
            if d is None:
                continue
            if ca_prev is None or ca_cur is None:
                continue
            omega = _dihedral(ca_prev.pos, c_prev.pos, n_cur.pos, ca_cur.pos)
            omegas.append(omega)
            if abs(omega) < 30.0:
                cis.append({"chain": chain.name, "resnum": cur.seqid.num,
                            "resname": cur.name, "omega": round(omega, 1),
                            "proline": cur.name == "PRO"})
    non_planar = sum(1 for o in omegas if 30.0 <= abs(o) <= 150.0)
    return {
        "atoms_checked": len(coords),
        "clash_count": len(clashes),
        "worst_clashes": clashes[:25],
        "chain_breaks": breaks,
        "cis_peptides": cis,
        "cis_nonproline": [c for c in cis if not c["proline"]],
        "nonplanar_omega": non_planar,
    }


def _dihedral(p0, p1, p2, p3) -> float:
    """Двугранный угол в градусах по четырём точкам (gemmi.Position или кортежи).

    Обычная схема с проекцией на плоскость, перпендикулярную центральной связи.
    Транс-пептид даёт около 180°, цис — около 0°.
    """
    import numpy as np

    def vec(p):
        return np.asarray(p if isinstance(p, (tuple, list)) else (p.x, p.y, p.z),
                          dtype=float)

    a, b, c, d = vec(p0), vec(p1), vec(p2), vec(p3)
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / max(np.linalg.norm(b1), 1e-9)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return -math.degrees(math.atan2(y, x))


def molprobity(pdb: Path, log) -> dict:
    """Рамачандран, ротамеры, C-beta и clashscore из mmtbx (пакет cctbx-base).

    Каждая проверка в своём try: образ можно собрать и без cctbx, а clashscore
    вдобавок зовёт внешний probe, которого может не оказаться.
    """
    try:
        import iotbx.pdb
    except Exception as e:
        return {"available": False, "reason": f"cctbx в образе нет ({e})"}
    try:
        hierarchy = iotbx.pdb.input(file_name=str(pdb)).construct_hierarchy()
        hierarchy.atoms().reset_i_seq()
    except Exception as e:
        return {"available": False, "reason": f"iotbx не разобрал файл: {e}"}

    result: dict = {"available": True}
    try:
        from mmtbx.validation.ramalyze import ramalyze
        r = ramalyze(pdb_hierarchy=hierarchy, outliers_only=False)
        result["ramachandran"] = {
            "favored_percent": round(r.percent_favored, 2),
            "allowed_percent": round(r.percent_allowed, 2),
            "outliers_percent": round(r.percent_outliers, 2),
            "outliers": [f"{x.chain_id}/{x.resname}{x.resseq.strip()}"
                         for x in r.results if x.is_outlier()][:50],
        }
    except Exception as e:
        result["ramachandran"] = {"error": str(e)}
    try:
        from mmtbx.validation.rotalyze import rotalyze
        r = rotalyze(pdb_hierarchy=hierarchy, outliers_only=False)
        result["rotamers"] = {
            "outliers_percent": round(r.percent_outliers, 2),
            "outliers": [f"{x.chain_id}/{x.resname}{x.resseq.strip()}"
                         for x in r.results if x.is_outlier()][:100],
        }
    except Exception as e:
        result["rotamers"] = {"error": str(e)}
    try:
        from mmtbx.validation.cbetadev import cbetadev
        r = cbetadev(pdb_hierarchy=hierarchy, outliers_only=True)
        result["cbeta_deviations"] = {"outliers": r.n_outliers}
    except Exception as e:
        result["cbeta_deviations"] = {"error": str(e)}
    try:
        from mmtbx.validation.clashscore import clashscore
        r = clashscore(pdb_hierarchy=hierarchy, keep_hydrogens=False)
        result["clashscore"] = round(float(r.get_clashscore()), 2)
    except Exception as e:
        result["clashscore"] = None
        result["clashscore_error"] = str(e)
        log.write(f"clashscore не посчитался: {e}\n")
    return result


# ----------------------------------------------------- выравнивание и гомологи


def align_report(ref: Path, mobile: Path, out: Path, log, tool: str = "auto") -> dict:
    """TM-score и RMSD между двумя структурами (US-align, иначе TM-align)."""
    binary = tool
    if tool == "auto":
        binary = next((b for b in ("USalign", "TMalign") if shutil.which(b)), "")
    if not binary or shutil.which(binary) is None:
        raise StructError("в образе нет ни USalign, ни TMalign")
    sup = out / "superposed"
    text = run([binary, str(mobile), str(ref), "-o", str(sup)], log, check=False)
    (out / "align.txt").write_text(text, encoding="utf-8")
    parsed = parse_align(text)
    if parsed.get("tm_score_ref") is None and parsed.get("tm_score_mobile") is None:
        raise StructError(f"{binary} не вернул TM-score:\n" + text.strip()[-500:])
    parsed["tool"] = binary
    parsed["files"] = {"align_txt": "align.txt",
                       "superposed_pdb": f"{sup.name}.pdb"
                       if (out / f"{sup.name}.pdb").exists() else None}
    return parsed


def parse_align(text: str) -> dict:
    """TM-score, RMSD, длина выравнивания и тождественность из вывода US/TM-align."""
    out: dict = {"tm_score_mobile": None, "tm_score_ref": None, "rmsd": None,
                 "aligned_length": None, "seq_identity": None}
    seen = 0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("TM-score="):
            try:
                value = float(s.split("=")[1].split()[0])
            except (IndexError, ValueError):
                continue
            # Первый TM-score нормирован по длине первой структуры (mobile),
            # второй — по второй (ref). Так печатают и TM-align, и US-align.
            out["tm_score_mobile" if seen == 0 else "tm_score_ref"] = value
            seen += 1
        elif "Aligned length" in s:
            for part in s.split(","):
                part = part.strip()
                if part.startswith("Aligned length"):
                    out["aligned_length"] = int(float(part.split("=")[1]))
                elif part.startswith("RMSD"):
                    out["rmsd"] = float(part.split("=")[1])
                elif "Seq_ID" in part:
                    out["seq_identity"] = float(part.split("=")[-1])
    return out


def homologs_report(pdb: Path, out: Path, log, db: str, max_seqs: int = 50,
                    evalue: float = 1e-3, threads: int | None = None,
                    sensitivity: float = 9.5) -> dict:
    """Гомологи по структуре через Foldseek easy-search.

    База в образ не кладётся: монтируй её в /databases. Если базы нет, честно
    говорим об этом вместо того, чтобы лезть в сеть посреди прогона.
    """
    if shutil.which("foldseek") is None:
        raise StructError("foldseek не найден в образе")
    db_path = Path(db)
    if not db_path.is_absolute():
        db_path = DB_DIR / db
    if not (db_path.exists() or Path(str(db_path) + ".dbtype").exists()):
        raise StructError(
            f"база Foldseek {db_path} не найдена. Смонтируй каталог с базами "
            f"(-v /srv/foldseek:{DB_DIR}) или скачай её: "
            f"foldseek databases PDB {DB_DIR}/pdb {DB_DIR}/tmp")
    fields = ("query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,"
              "evalue,bits,prob,alntmscore,lddt,taxname")
    hits_file = out / "foldseek_hits.tsv"
    cmd = ["foldseek", "easy-search", str(pdb), str(db_path), str(hits_file),
           str(out / "foldseek_tmp"), "--format-output", fields,
           "--max-seqs", str(max_seqs), "-e", str(evalue), "-s", str(sensitivity)]
    if threads:
        cmd += ["--threads", str(threads)]
    run(cmd, log)
    names = fields.split(",")
    hits = []
    for line in hits_file.read_text(errors="ignore").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) != len(names):
            continue
        hit = dict(zip(names, parts))
        for key in ("fident", "evalue", "bits", "prob", "alntmscore", "lddt"):
            try:
                hit[key] = float(hit[key])
            except (KeyError, ValueError):
                pass
        hits.append(hit)
    hits.sort(key=lambda h: h.get("evalue", 1.0))
    shutil.rmtree(out / "foldseek_tmp", ignore_errors=True)
    return {"database": str(db_path), "hits_found": len(hits), "hits": hits[:max_seqs],
            "files": {"hits_tsv": hits_file.name}}


# --------------------------------------------------------------------- досье


def describe(pdb: Path, out: Path, log, args) -> dict:
    """Полное досье: состав, доверие, вторичная структура, поверхность,
    карманы, геометрия. Каждый блок считается независимо: упавший инструмент
    не роняет всё досье, а попадает в блок `failed`."""
    st = read_structure(pdb)
    dossier: dict = {"composition": chain_report(st), "confidence": plddt_report(st)}
    failed = {}
    blocks = {
        "dssp": lambda: dssp_report(pdb, out, log),
        "sasa": lambda: sasa_report(pdb, out, log),
        "geometry": lambda: geometry_report(pdb, out, log,
                                            with_molprobity=not args.no_molprobity),
    }
    if not args.no_pockets:
        blocks["pockets"] = lambda: pockets_report(pdb, out, log, top=args.top_pockets)
    for name, fn in blocks.items():
        try:
            dossier[name] = fn()
        except Exception as e:  # noqa: BLE001 — досье важнее одного блока
            failed[name] = f"{type(e).__name__}: {e}"
            log.write(f"блок {name} не посчитался: {e}\n")
    if failed:
        dossier["failed"] = failed
    write_table(dossier["confidence"].get("per_residue") or [], out / "plddt.tsv")
    dossier["fasta"] = to_fasta(dossier["composition"], args.name)
    (out / "sequence.fasta").write_text(dossier["fasta"], encoding="utf-8")
    dossier["files"] = {"fasta": "sequence.fasta", "plddt_table": "plddt.tsv"}
    dossier["summary"] = summarize(dossier)
    (out / "dossier.md").write_text("\n".join("- " + s for s in dossier["summary"]) + "\n",
                                    encoding="utf-8")
    dossier["files"]["dossier_md"] = "dossier.md"
    return dossier


def to_fasta(composition: dict, name: str) -> str:
    """FASTA для запросов в UniProt и NCBI: их делает уже сторона agentlab."""
    return "".join(f">{name}_{c['chain']} {c['residues']} aa\n{c['sequence']}\n"
                   for c in composition["chains"])


def summarize(dossier: dict) -> list[str]:
    """Короткие человеческие фразы по досье: их агент кладёт себе в контекст."""
    lines = []
    comp = dossier.get("composition", {})
    chains = comp.get("chains", [])
    if chains:
        lines.append(f"Цепей {len(chains)}, остатков всего {comp.get('total_residues')}: "
                     + ", ".join(f"{c['chain']} — {c['residues']} аа" for c in chains))
    known = comp.get("cofactors_recognised") or []
    if known:
        lines.append("В файле есть кофакторы/ионы: "
                     + ", ".join(f"{c['known_as']} ({c['resname']} ×{c['copies']})" for c in known))
    elif comp.get("hetero_groups"):
        lines.append("Гетерогруппы в файле: "
                     + ", ".join(f"{c['resname']} ×{c['copies']}" for c in comp["hetero_groups"]))
    else:
        lines.append("Кофакторов и лигандов в файле нет — это апо-модель. "
                     "Если белку нужен кофактор, карман может быть закрыт.")
    conf = dossier.get("confidence", {})
    if conf.get("looks_like_plddt"):
        lines.append(f"pLDDT: среднее {conf['mean']}, ниже 70 — "
                     f"{round(conf.get('fraction_below_70', 0) * 100)}% остатков")
        segs = conf.get("low_confidence_segments") or []
        if segs:
            lines.append("Неуверенные участки (pLDDT<70): "
                         + ", ".join(f"{s['chain']}:{s['start']}-{s['end']}" for s in segs[:8])
                         + (" и ещё" if len(segs) > 8 else ""))
    elif conf.get("note"):
        lines.append(conf["note"])
    dssp = dossier.get("dssp")
    if dssp:
        f = dssp["ss_fractions"]
        lines.append(f"Вторичная структура: спирали {round(f['helix'] * 100)}%, "
                     f"листы {round(f['sheet'] * 100)}%, петли {round(f['coil'] * 100)}%; "
                     f"погружённых остатков {dssp['buried_residues']}, "
                     f"экспонированных {dssp['exposed_residues']}")
    pockets = dossier.get("pockets")
    if pockets and pockets.get("pockets"):
        top = pockets["pockets"][0]
        lines.append(f"Карманов найдено {pockets['pockets_found']}; у лучшего "
                     f"druggability {top.get('druggability_score')}, "
                     f"объём {top.get('volume')} Å³, остатков в выстилке "
                     f"{len(top.get('residues') or [])}")
    geo = dossier.get("geometry", {})
    quick = geo.get("quick") if isinstance(geo, dict) else None
    if quick:
        lines.append(f"Геометрия: клешей {quick['clash_count']}, разрывов цепи "
                     f"{len(quick['chain_breaks'])}, цис-пептидов не-Pro "
                     f"{len(quick['cis_nonproline'])}")
    comp_block = geo.get("completeness") if isinstance(geo, dict) else None
    if comp_block and comp_block.get("residues_with_missing_atoms"):
        lines.append(f"Остатков с недостающими тяжёлыми атомами: "
                     f"{comp_block['residues_with_missing_atoms']}")
    mp = geo.get("molprobity") if isinstance(geo, dict) else None
    if isinstance(mp, dict) and mp.get("available"):
        rama = mp.get("ramachandran", {})
        rota = mp.get("rotamers", {})
        if "favored_percent" in rama:
            lines.append(f"MolProbity: Рамачандран favored {rama['favored_percent']}%, "
                         f"выбросов {rama['outliers_percent']}%; ротамерных выбросов "
                         f"{rota.get('outliers_percent')}%; clashscore {mp.get('clashscore')}")
    if dossier.get("failed"):
        lines.append("Не посчиталось: " + ", ".join(dossier["failed"]))
    return lines


# ------------------------------------------------------------- info / selftest


def collect_info() -> dict:
    try:
        import iotbx.pdb  # noqa: F401
        cctbx = True
    except Exception:
        cctbx = False
    dbs = []
    if DB_DIR.exists():
        dbs = sorted({p.name.removesuffix(".dbtype") for p in DB_DIR.glob("*.dbtype")})
    return {
        "image": "ai-lab-struct",
        "tools": {
            "mkdssp": tool_version("mkdssp", ["--version"]),
            "freesasa": tool_version("freesasa", ["--version"], "freesasa"),
            "fpocket": tool_version("fpocket", ["-v"], "fpocket"),
            "foldseek": tool_version("foldseek", ["version"]),
            "USalign": tool_version("USalign", ["-version"], "version"),
            "TMalign": tool_version("TMalign", ["-version"], "version"),
            "probe": tool_version("probe", ["-version"], "probe"),
            "reduce": tool_version("reduce", ["-version"], "reduce"),
            "gemmi": tool_version("gemmi", ["--version"]),
            "propka": tool_version("propka3", ["--version"]),
        },
        "python_packages": _py_versions(),
        "molprobity_available": cctbx,
        "foldseek_databases": dbs,
        "work_dir": str(WORK),
        "db_dir": str(DB_DIR),
        "commands": ["info", "selftest", "describe", "seq", "dssp", "sasa",
                     "pockets", "geometry", "align", "homologs"],
    }


def _py_versions() -> dict:
    import importlib.metadata as meta

    out = {"python": sys.version.split()[0]}
    for pkg in ("gemmi", "biopython", "numpy", "scipy", "freesasa", "pandas"):
        try:
            out[pkg] = meta.version(pkg)
        except Exception:
            out[pkg] = "нет"
    return out


def do_selftest() -> int:
    """Проверка без расчётов на реальных данных: инструменты на месте и
    отрабатывают на крошечном синтетическом пептиде."""
    info = collect_info()
    checks = [(f"{name} на месте", value != "нет" and not str(value).startswith("ошибка"))
              for name, value in info["tools"].items()
              if name not in {"probe", "reduce", "propka", "TMalign"}]
    checks.append(("gemmi импортируется", info["python_packages"]["gemmi"] != "нет"))
    checks.append(("freesasa (python) импортируется",
                   info["python_packages"]["freesasa"] != "нет"))

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        pdb = tmp_path / "mini.pdb"
        pdb.write_text(MINI_PDB, encoding="utf-8")
        log = log_open(tmp_path)
        try:
            st = read_structure(pdb)
            checks.append(("разбор PDB", chain_report(st)["total_residues"] == 3))
            checks.append(("быстрая геометрия", "clash_count" in quick_geometry(st)))
        except Exception as e:
            checks.append((f"разбор PDB: {e}", False))
        try:
            dssp_report(pdb, tmp_path, log)
            checks.append(("mkdssp считает", True))
        except Exception as e:
            # Три остатка — слишком мало для вторичной структуры; важно, что
            # бинарник запускается и не падает по другой причине.
            checks.append((f"mkdssp считает ({e})", False))
        try:
            checks.append(("freesasa считает",
                           (sasa_report(pdb, tmp_path, log).get("total_sasa") or 0) > 0))
        except Exception as e:
            checks.append((f"freesasa считает: {e}", False))
        log.close()

    ok = True
    for name, passed in checks:
        print(f"[{'ok ' if passed else 'НЕТ'}] {name}")
        ok = ok and passed
    print(f"[{'ok ' if info['molprobity_available'] else '   '}] "
          "MolProbity (cctbx): " + ("есть" if info["molprobity_available"]
                                    else "нет, образ собран с WITH_CCTBX=0"))
    print(f"[{'ok ' if info['foldseek_databases'] else '   '}] базы Foldseek: "
          + (", ".join(info["foldseek_databases"]) if info["foldseek_databases"]
             else f"нет (смонтируй каталог в {DB_DIR})"))
    return 0 if ok else 1


# Трипептид Ala-Gly-Ser для самопроверки: нужен только чтобы инструменты
# что-нибудь прожевали и отдали непустой результат.
MINI_PDB = """\
ATOM      1  N   ALA A   1      -1.458   0.000   0.000  1.00 90.00           N
ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C
ATOM      3  C   ALA A   1       0.551   1.422   0.000  1.00 90.00           C
ATOM      4  O   ALA A   1      -0.191   2.398  -0.055  1.00 90.00           O
ATOM      5  CB  ALA A   1       0.533  -0.774  -1.199  1.00 90.00           C
ATOM      6  N   GLY A   2       1.871   1.546   0.062  1.00 85.00           N
ATOM      7  CA  GLY A   2       2.541   2.840   0.065  1.00 85.00           C
ATOM      8  C   GLY A   2       4.043   2.651   0.212  1.00 85.00           C
ATOM      9  O   GLY A   2       4.517   1.558   0.527  1.00 85.00           O
ATOM     10  N   SER A   3       4.810   3.711  -0.019  1.00 60.00           N
ATOM     11  CA  SER A   3       6.263   3.665   0.094  1.00 60.00           C
ATOM     12  C   SER A   3       6.880   4.998  -0.313  1.00 60.00           C
ATOM     13  O   SER A   3       6.176   5.920  -0.731  1.00 60.00           O
ATOM     14  CB  SER A   3       6.690   3.313   1.520  1.00 60.00           C
ATOM     15  OG  SER A   3       8.096   3.230   1.618  1.00 60.00           O
TER      16      SER A   3
END
"""


# ----------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="struct",
        description="Анализ структуры белка в контейнере: DSSP, SASA, карманы, "
                    "геометрия, выравнивание, гомологи")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="что есть в образе (JSON)")
    sub.add_parser("selftest", help="проверить инструменты на тестовом пептиде")

    def common(sp):
        sp.add_argument("--structure", "-s", required=True,
                        help="PDB, mmCIF или .gz — путь внутри /work")
        sp.add_argument("--out", "-o", default=None,
                        help="папка результата, по умолчанию /work/analysis/<name>")
        sp.add_argument("--name", default="model", help="имя модели в результатах")

    d = sub.add_parser("describe", help="полное досье о структуре")
    common(d)
    d.add_argument("--no-pockets", action="store_true", help="не искать карманы")
    d.add_argument("--no-molprobity", action="store_true",
                   help="не считать Рамачандран, ротамеры и clashscore")
    d.add_argument("--top-pockets", type=int, default=10)

    common(sub.add_parser("seq", help="последовательности, состав, кофакторы"))
    common(sub.add_parser("dssp", help="вторичная структура и доступность"))

    sa = sub.add_parser("sasa", help="площадь доступной поверхности")
    common(sa)
    sa.add_argument("--no-hetatm", action="store_true",
                    help="не учитывать гетероатомы (по умолчанию учитываем)")

    pk = sub.add_parser("pockets", help="полости и карманы (fpocket)")
    common(pk)
    pk.add_argument("--min-score", type=float, default=0.0,
                    help="порог druggability score")
    pk.add_argument("--top-pockets", type=int, default=10)

    g = sub.add_parser("geometry", help="клеши, разрывы, Рамачандран, ротамеры")
    common(g)
    g.add_argument("--no-molprobity", action="store_true")

    al = sub.add_parser("align", help="TM-score и RMSD относительно эталона")
    common(al)
    al.add_argument("--ref", required=True, help="эталонная структура")
    al.add_argument("--tool", choices=["auto", "USalign", "TMalign"], default="auto")

    hm = sub.add_parser("homologs", help="гомологи по структуре (Foldseek)")
    common(hm)
    hm.add_argument("--db", default="pdb",
                    help="имя базы в /databases или полный путь")
    hm.add_argument("--max-seqs", type=int, default=50)
    hm.add_argument("--evalue", type=float, default=1e-3)
    hm.add_argument("--sensitivity", type=float, default=9.5)
    hm.add_argument("--threads", type=int, default=None)
    return p


def dispatch(args, pdb: Path, out: Path, log) -> dict:
    if args.command == "describe":
        return describe(pdb, out, log, args)
    if args.command == "seq":
        st = read_structure(pdb)
        comp = chain_report(st)
        fasta = to_fasta(comp, args.name)
        (out / "sequence.fasta").write_text(fasta, encoding="utf-8")
        return {"composition": comp, "confidence": plddt_report(st), "fasta": fasta,
                "files": {"fasta": "sequence.fasta"}}
    if args.command == "dssp":
        return dssp_report(pdb, out, log)
    if args.command == "sasa":
        return sasa_report(pdb, out, log, hetatm=not args.no_hetatm)
    if args.command == "pockets":
        return pockets_report(pdb, out, log, min_score=args.min_score,
                              top=args.top_pockets)
    if args.command == "geometry":
        return geometry_report(pdb, out, log, with_molprobity=not args.no_molprobity)
    if args.command == "align":
        ref = Path(args.ref)
        if not ref.exists():
            raise StructError(f"нет файла эталона {ref}")
        return align_report(as_pdb(ref, out / "prepared", log), pdb, out, log,
                            tool=args.tool)
    if args.command == "homologs":
        return homologs_report(pdb, out, log, db=args.db, max_seqs=args.max_seqs,
                               evalue=args.evalue, threads=args.threads,
                               sensitivity=args.sensitivity)
    raise StructError(f"неизвестная команда {args.command}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "info":
        print(json.dumps(collect_info(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "selftest":
        return do_selftest()

    out = Path(args.out) if args.out else WORK / "analysis" / args.name
    out = out.resolve()
    log = log_open(out)
    started = time.time()
    result = {
        "analysis": args.command,
        "name": args.name,
        "status": "error",
        "structure": args.structure,
        "out_dir": str(out),
        "log": "struct.log",
    }
    try:
        src = Path(args.structure)
        if not src.exists():
            raise StructError(f"нет файла структуры {args.structure}")
        prepared = out / "prepared"
        prepared.mkdir(parents=True, exist_ok=True)
        pdb = as_pdb(src, prepared, log)
        log.write(f"=== {args.command}, {time.strftime('%F %T')}, вход {pdb}\n")
        result.update(dispatch(args, pdb, out, log))
        result["status"] = "ok"
    except StructError as e:
        result["error"] = str(e)
    except Exception as e:  # noqa: BLE001 — любая поломка должна попасть в result.json
        result["error"] = f"{type(e).__name__}: {e}"
        log.write(f"ОШИБКА: {type(e).__name__}: {e}\n")
    finally:
        result["duration_sec"] = round(time.time() - started, 1)
        (out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log.close()

    print("RESULT_JSON=" + json.dumps(compact(result), ensure_ascii=False))
    if result["status"] != "ok":
        print("Анализ не прошёл: " + str(result.get("error")), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
