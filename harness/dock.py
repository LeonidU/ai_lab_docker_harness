#!/usr/bin/env python3
"""Харнесс образа: один вход для трёх докеров.

Зачем он есть. У Vina, DiffDock и PandaDock разные входы (pdbqt против pdb,
SMILES против sdf), разные выходы и разные окружения. artificial_lab не должен
про это знать: он запускает контейнер, передаёт рецептор, лиганд и бокс, а
обратно получает один и тот же JSON со списком поз и оценок.

    dock info
    dock selftest
    dock vina      --receptor rec.pdb --ligand "CCO" --center 10 20 30 --size 20 20 20
    dock pandadock --receptor rec.pdb --ligand lig.sdf --center 10 20 30 --size 20 20 20
    dock diffdock  --receptor rec.pdb --ligand "CCO"

Контракт по файлам: всё, что нужно прогону, лежит под /work (монтируется с
хоста). Результат — <out>/result.json, он же печатается в stdout последней
строкой с префиксом RESULT_JSON=. Полный лог команд — <out>/dock.log.

Коды возврата: 0 — успех, 1 — ошибка запуска или докинга, 2 — неверные
аргументы. При любом исходе result.json пишется.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

DIFFDOCK_DIR = Path(os.environ.get("DIFFDOCK_DIR", "/opt/diffdock"))
WORK = Path(os.environ.get("DOCK_WORK", "/work"))

# Сколько свободной видеопамяти просит каждый движок. Числа с запасом по опыту
# прогонов: DiffDock держит ESM2-650M плюс диффузию, PandaDock — только батч поз.
VRAM_GB = {"diffdock": 6.0, "pandadock": 2.0, "vina": 0.0}

VAST_HINT = (
    "Видеопамяти на этой карте не хватает ({free:.1f} ГБ свободно, нужно около "
    "{need:.1f} ГБ). Варианты: уменьшить --samples/--n-chains, запустить с "
    "--device cpu или перенести расчёт на арендованный GPU (vast.ai)."
)


# --------------------------------------------------------------------- утилиты


class DockError(RuntimeError):
    """Ошибка, о которой осмысленно рассказать вызывающей стороне."""


def log_open(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    return (out / "dock.log").open("a", encoding="utf-8")


def run(cmd: list[str], log, cwd: Path | None = None, env: dict | None = None) -> str:
    """Запустить команду, сложить вывод в лог и вернуть его же текстом."""
    line = f"$ {' '.join(shlex.quote(c) for c in cmd)}\n"
    log.write(line)
    log.flush()
    proc = subprocess.run(
        cmd, cwd=str(cwd) if cwd else None, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    log.write(proc.stdout or "")
    log.flush()
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").strip().splitlines()[-20:])
        raise DockError(f"команда вернула {proc.returncode}: {' '.join(cmd[:3])}…\n{tail}")
    return proc.stdout or ""


def micromamba(env_name: str, *args: str) -> list[str]:
    return ["micromamba", "run", "-n", env_name, *args]


def gpu_state() -> dict:
    """Что с GPU: видит ли torch карту и сколько на ней свободно."""
    try:
        import torch
    except Exception as e:  # pragma: no cover — torch в образе есть всегда
        return {"available": False, "reason": f"torch не импортируется: {e}"}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "torch.cuda.is_available() == False",
                "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    free, total = torch.cuda.mem_get_info(0)
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "free_gb": round(free / 2**30, 2),
        "total_gb": round(total / 2**30, 2),
        "count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }


def pick_device(requested: str, engine: str, gpu: dict) -> str:
    """auto|cuda|cpu -> cuda|cpu, с предупреждением про нехватку видеопамяти.

    Предупреждение идёт в stderr: Леонид читает его прямо в терминале, а
    artificial_lab кладёт stderr контейнера в журнал прогона.
    """
    if requested == "cpu":
        return "cpu"
    if not gpu.get("available"):
        if requested == "cuda":
            raise DockError(
                "запрошен --device cuda, но GPU не виден: "
                f"{gpu.get('reason')}. Контейнер запущен с --gpus all?")
        print("GPU не виден, считаю на CPU: " + str(gpu.get("reason")), file=sys.stderr)
        return "cpu"
    need = VRAM_GB.get(engine, 0.0)
    free = gpu.get("free_gb", 0.0)
    if need and free < need:
        print(VAST_HINT.format(free=free, need=need), file=sys.stderr)
        if requested == "auto" and engine != "diffdock":
            print("Переключаюсь на CPU.", file=sys.stderr)
            return "cpu"
        # DiffDock на CPU считает часы — лучше честно попробовать GPU и упасть,
        # чем молча уйти в бесконечный расчёт.
    return "cuda"


# ------------------------------------------------------------------ подготовка


def ligand_to_sdf(ligand: str, workdir: Path, log) -> Path:
    """Привести лиганд к 3D sdf. На входе путь к файлу или строка SMILES."""
    src = Path(ligand)
    out = workdir / "ligand.sdf"
    if src.exists():
        suffix = src.suffix.lower()
        if suffix == ".sdf":
            shutil.copy(src, out)
            return out
        if suffix in {".mol", ".mol2", ".pdb", ".pdbqt", ".xyz"}:
            run(["obabel", str(src), "-O", str(out), "--gen3d", "--partialcharge", "gasteiger"], log)
            return out
        raise DockError(f"не знаю, что делать с файлом лиганда {src.name}")
    # не файл — считаем, что это SMILES
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(ligand)
    if mol is None:
        raise DockError(f"не разобрал ни файл, ни SMILES: {ligand!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise DockError("rdkit не смог построить 3D-конформацию лиганда")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    mol.SetProp("_Name", "ligand")
    Chem.SDWriter(str(out)).write(mol)
    return out


def receptor_to_pdbqt(receptor: Path, workdir: Path, log) -> Path:
    """Рецептор в pdbqt для Vina. Готовый pdbqt берём как есть."""
    if receptor.suffix.lower() == ".pdbqt":
        return receptor
    out = workdir / "receptor.pdbqt"
    # -xr = жёсткий рецептор (без ветвей торсий), заряды Gasteiger.
    run(["obabel", str(receptor), "-O", str(out), "-xr", "--partialcharge", "gasteiger"], log)
    return out


def ligand_to_pdbqt(sdf: Path, workdir: Path, log) -> Path:
    out = workdir / "ligand.pdbqt"
    run(["mk_prepare_ligand.py", "-i", str(sdf), "-o", str(out)], log)
    return out


def box_from_args(args, log) -> tuple[list[float], list[float]]:
    """Центр и размер бокса: явно заданные или вычисленные по эталонному лиганду."""
    if args.center and args.size:
        return list(args.center), list(args.size)
    if args.autobox_ligand:
        ref = Path(args.autobox_ligand)
        if not ref.exists():
            raise DockError(f"нет файла эталонного лиганда {ref}")
        coords = _coords(ref)
        if not coords:
            raise DockError(f"в {ref.name} не нашлось координат")
        lo = [min(c[i] for c in coords) for i in range(3)]
        hi = [max(c[i] for c in coords) for i in range(3)]
        pad = args.autobox_pad
        center = [round((lo[i] + hi[i]) / 2, 3) for i in range(3)]
        size = [round(hi[i] - lo[i] + 2 * pad, 3) for i in range(3)]
        log.write(f"бокс по {ref.name}: center={center} size={size}\n")
        return center, size
    raise DockError("нужен бокс: --center X Y Z --size X Y Z либо --autobox-ligand файл")


def _coords(path: Path) -> list[tuple[float, float, float]]:
    """Координаты атомов из pdb/pdbqt/sdf — без rdkit, чтобы не падать на химии."""
    text = path.read_text(errors="ignore")
    out: list[tuple[float, float, float]] = []
    if path.suffix.lower() in {".pdb", ".pdbqt", ".ent"}:
        for line in text.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                try:
                    out.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                except ValueError:
                    continue
        return out
    lines = text.splitlines()
    if len(lines) > 3 and len(lines[3]) >= 6:  # sdf: счётная строка
        try:
            n_atoms = int(lines[3][:3])
        except ValueError:
            n_atoms = 0
        for line in lines[4:4 + n_atoms]:
            parts = line.split()
            if len(parts) >= 4:
                out.append((float(parts[0]), float(parts[1]), float(parts[2])))
    return out


# -------------------------------------------------------------------- движки


def engine_vina(args, out: Path, log, device: str) -> dict:
    from vina import Vina

    prep = out / "prepared"
    prep.mkdir(parents=True, exist_ok=True)
    receptor = receptor_to_pdbqt(Path(args.receptor), prep, log)
    lig_sdf = ligand_to_sdf(args.ligand, prep, log)
    lig_pdbqt = (Path(args.ligand) if Path(args.ligand).suffix.lower() == ".pdbqt"
                 and Path(args.ligand).exists() else ligand_to_pdbqt(lig_sdf, prep, log))
    center, size = box_from_args(args, log)

    v = Vina(sf_name=args.scoring, cpu=args.cpu, seed=args.seed or 0, verbosity=1)
    v.set_receptor(str(receptor))
    v.set_ligand_from_file(str(lig_pdbqt))
    v.compute_vina_maps(center=center, box_size=size, spacing=args.grid_spacing)
    log.write(f"vina: scoring={args.scoring} exhaustiveness={args.exhaustiveness}\n")
    v.dock(exhaustiveness=args.exhaustiveness, n_poses=args.poses)

    poses_pdbqt = out / "poses.pdbqt"
    v.write_poses(str(poses_pdbqt), n_poses=args.poses, overwrite=True)
    energies = v.energies(n_poses=args.poses)
    poses_sdf = out / "poses.sdf"
    try:
        run(["obabel", str(poses_pdbqt), "-O", str(poses_sdf)], log)
    except DockError as e:  # sdf — удобство, не обязанность
        log.write(f"не смог конвертировать позы в sdf: {e}\n")
        poses_sdf = None

    poses = [
        {"rank": i + 1, "score": round(float(row[0]), 3),
         "score_kind": "affinity_kcal_mol", "file": poses_pdbqt.name, "model": i + 1}
        for i, row in enumerate(energies)
    ]
    return {
        "poses": poses,
        "box": {"center": center, "size": size},
        "files": {k: v for k, v in {
            "poses_pdbqt": poses_pdbqt.name,
            "poses_sdf": poses_sdf.name if poses_sdf else None,
            "receptor_pdbqt": str(receptor),
        }.items() if v},
        "params": {"scoring": args.scoring, "exhaustiveness": args.exhaustiveness,
                   "n_poses": args.poses, "cpu": args.cpu, "device": "cpu"},
    }


def engine_pandadock(args, out: Path, log, device: str) -> dict:
    prep = out / "prepared"
    prep.mkdir(parents=True, exist_ok=True)
    lig_sdf = ligand_to_sdf(args.ligand, prep, log)
    center, size = box_from_args(args, log)
    pd_out = out / "pandadock"

    cmd = [
        "pandadock", "dock",
        "-r", str(Path(args.receptor).resolve()),
        "-l", str(lig_sdf),
        "--center", *[str(c) for c in center],
        "--box", *[str(s) for s in size],
        "-o", str(pd_out),
        "--num-poses", str(args.poses),
        "--scoring", args.pandadock_scoring,
        "--device", device,
        "--n-chains", str(args.n_chains),
        "--workers", str(args.cpu),
    ]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    if args.exhaustiveness:
        cmd += ["--exhaustiveness", str(args.exhaustiveness)]
    if args.rescoring != "none":
        cmd += ["--rescoring", args.rescoring]
    run(cmd, log, cwd=out)

    poses = _poses_from_sdf(pd_out / "poses.sdf", "pandadock_score")
    files = {p.name: str(p.relative_to(out)) for p in sorted(pd_out.glob("*"))
             if p.is_file() and p.suffix in {".sdf", ".json", ".html", ".pdf", ".csv"}}
    return {
        "poses": poses,
        "box": {"center": center, "size": size},
        "files": files,
        "params": {"scoring": args.pandadock_scoring, "device": device,
                   "n_chains": args.n_chains, "n_poses": args.poses,
                   "rescoring": args.rescoring},
    }


def _poses_from_sdf(sdf: Path, score_kind: str) -> list[dict]:
    """Позы из sdf: ранг, имя и любое поле, похожее на оценку."""
    if not sdf.exists():
        return []
    from rdkit import Chem

    poses = []
    for i, mol in enumerate(Chem.SDMolSupplier(str(sdf), removeHs=False)):
        if mol is None:
            continue
        score = None
        for key in ("score", "Score", "affinity", "binding_affinity", "energy",
                    "pandadock_score", "confidence"):
            if mol.HasProp(key):
                try:
                    score = float(mol.GetProp(key))
                    break
                except ValueError:
                    continue
        poses.append({"rank": i + 1, "score": score, "score_kind": score_kind,
                      "file": sdf.name, "model": i + 1,
                      "name": mol.GetProp("_Name") if mol.HasProp("_Name") else None})
    return poses


def engine_diffdock(args, out: Path, log, device: str) -> dict:
    """DiffDock из соседнего окружения.

    На вход ему нужен PDB рецептора и описание лиганда (SMILES или файл). Бокс
    не нужен: DiffDock ищет карман сам, поэтому --center/--size здесь не
    используются. Веса лежат в /opt/diffdock/workdir, inference.py ждёт их по
    относительному пути, поэтому запускаем с cwd=/opt/diffdock.
    """
    receptor = Path(args.receptor).resolve()
    if receptor.suffix.lower() not in {".pdb", ".ent"}:
        raise DockError("DiffDock принимает рецептор только в PDB")
    ligand = args.ligand
    if Path(ligand).exists():
        ligand = str(Path(ligand).resolve())

    dd_out = out / "diffdock"
    env = dict(os.environ)
    if device == "cpu":
        # Единственный надёжный способ спрятать карту от inference.py
        env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = micromamba(
        "diffdock", "python", "inference.py",
        "--config", "default_inference_args.yaml",
        "--protein_path", str(receptor),
        "--ligand_description", ligand,
        "--complex_name", args.name,
        "--out_dir", str(dd_out),
        "--samples_per_complex", str(args.samples),
        "--batch_size", str(args.batch_size),
        "--loglevel", "INFO",
    )
    if args.save_visualisation:
        cmd.append("--save_visualisation")
    run(cmd, log, cwd=DIFFDOCK_DIR, env=env)

    complex_dir = dd_out / args.name
    poses = []
    for sdf in sorted(complex_dir.glob("rank*_confidence*.sdf")):
        stem = sdf.stem
        rank = int(stem.split("_")[0].removeprefix("rank"))
        conf = float(stem.split("confidence")[1])
        poses.append({"rank": rank, "score": round(conf, 3),
                      "score_kind": "diffdock_confidence",
                      "file": str(sdf.relative_to(out))})
    poses.sort(key=lambda p: p["rank"])
    if not poses:
        raise DockError(f"DiffDock не оставил ни одной позы в {complex_dir}")
    return {
        "poses": poses,
        "box": None,
        "files": {"top_pose": str((complex_dir / "rank1.sdf").relative_to(out))
                  if (complex_dir / "rank1.sdf").exists() else None},
        "params": {"samples_per_complex": args.samples, "batch_size": args.batch_size,
                   "device": device},
    }


ENGINES = {"vina": engine_vina, "pandadock": engine_pandadock, "diffdock": engine_diffdock}


# ------------------------------------------------------------------ info/selftest


def collect_info() -> dict:
    def version(env_name: str, code: str) -> str:
        try:
            r = subprocess.run(micromamba(env_name, "python", "-c", code),
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               text=True, timeout=300)
            return r.stdout.strip() or "?"
        except Exception as e:  # pragma: no cover
            return f"ошибка: {e}"

    gpu = gpu_state()
    weights = DIFFDOCK_DIR / "workdir" / "v1.1" / "score_model"
    esm = Path(os.environ.get("TORCH_HOME", "/opt/caches/torch")) / "hub" / "checkpoints"
    return {
        "image": "ai-lab-dock",
        "engines": {
            "vina": version("dock", "import vina; print(vina.__version__)"),
            "pandadock": version("dock", "import importlib.metadata as m; print(m.version('pandadock'))"),
            "diffdock": {
                "torch": version("diffdock", "import torch; print(torch.__version__)"),
                "weights": weights.exists(),
                "esm2_650M": any(esm.glob("esm2_t33_650M*")) if esm.exists() else False,
            },
        },
        "python": {
            "dock": version("dock", "import sys; print(sys.version.split()[0])"),
            "diffdock": version("diffdock", "import sys; print(sys.version.split()[0])"),
        },
        "gpu": gpu,
        "work_dir": str(WORK),
        "vram_required_gb": VRAM_GB,
    }


def do_selftest() -> int:
    """Проверка без расчётов: окружения на месте, импорты живые, веса лежат."""
    info = collect_info()
    checks = [
        ("vina импортируется", not info["engines"]["vina"].startswith("ошибка")),
        ("pandadock импортируется", not info["engines"]["pandadock"].startswith("ошибка")),
        ("torch в окружении diffdock", not info["engines"]["diffdock"]["torch"].startswith("ошибка")),
        ("obabel на месте", shutil.which("obabel") is not None),
        ("mk_prepare_ligand.py на месте", shutil.which("mk_prepare_ligand.py") is not None),
        ("inference.py DiffDock на месте", (DIFFDOCK_DIR / "inference.py").exists()),
        ("веса DiffDock в образе", info["engines"]["diffdock"]["weights"]),
        ("веса ESM2-650M в образе", info["engines"]["diffdock"]["esm2_650M"]),
    ]
    ok = True
    for name, passed in checks:
        print(f"[{'ok ' if passed else 'НЕТ'}] {name}")
        ok = ok and passed
    gpu = info["gpu"]
    print(f"[{'ok ' if gpu.get('available') else '   '}] GPU: "
          + (f"{gpu['name']}, свободно {gpu['free_gb']} из {gpu['total_gb']} ГБ"
             if gpu.get("available") else str(gpu.get("reason"))))
    # Отсутствие GPU — не провал самопроверки: образ умеет считать и на CPU.
    return 0 if ok else 1


# ----------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dock", description="Докинг в контейнере: vina, pandadock, diffdock")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="что есть в образе и виден ли GPU (JSON)")
    sub.add_parser("selftest", help="проверить окружения, веса и GPU")

    def common(sp, needs_box: bool):
        sp.add_argument("--receptor", "-r", required=True, help="PDB (или PDBQT для vina)")
        sp.add_argument("--ligand", "-l", required=True, help="файл лиганда или строка SMILES")
        sp.add_argument("--out", "-o", default=None,
                        help="папка результата, по умолчанию /work/results/<name>")
        sp.add_argument("--name", default="complex", help="имя комплекса в результатах")
        sp.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--cpu", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                        help="сколько потоков CPU отдать поиску")
        if needs_box:
            sp.add_argument("--center", nargs=3, type=float, metavar=("X", "Y", "Z"))
            sp.add_argument("--size", nargs=3, type=float, metavar=("X", "Y", "Z"))
            sp.add_argument("--autobox-ligand", default=None,
                            help="взять бокс по координатам этого лиганда (pdb/sdf)")
            sp.add_argument("--autobox-pad", type=float, default=4.0)
            sp.add_argument("--poses", type=int, default=9, help="сколько поз вернуть")
            sp.add_argument("--exhaustiveness", type=int, default=16)

    v = sub.add_parser("vina", help="AutoDock Vina (CPU)")
    common(v, needs_box=True)
    v.add_argument("--scoring", choices=["vina", "vinardo", "ad4"], default="vina")
    v.add_argument("--grid-spacing", type=float, default=0.375)

    pd = sub.add_parser("pandadock", help="PandaDock (CPU или CUDA)")
    common(pd, needs_box=True)
    pd.add_argument("--pandadock-scoring", choices=["vina", "vinardo", "physics_based"],
                    default="vina")
    pd.add_argument("--n-chains", type=int, default=512,
                    help="параллельных цепей поиска на GPU")
    pd.add_argument("--rescoring", choices=["none", "mmgbsa"], default="none")

    dd = sub.add_parser("diffdock", help="DiffDock (нужен GPU; бокс не нужен)")
    common(dd, needs_box=False)
    dd.add_argument("--samples", type=int, default=10, help="поз на комплекс")
    dd.add_argument("--batch-size", type=int, default=10)
    dd.add_argument("--save-visualisation", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "info":
        print(json.dumps(collect_info(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "selftest":
        return do_selftest()

    out = Path(args.out) if args.out else WORK / "results" / args.name
    out = out.resolve()
    log = log_open(out)
    started = time.time()
    gpu = gpu_state()
    result = {
        "engine": args.command,
        "name": args.name,
        "status": "error",
        "receptor": args.receptor,
        "ligand": args.ligand,
        "out_dir": str(out),
        "gpu": gpu,
        "log": "dock.log",
    }
    try:
        if not Path(args.receptor).exists():
            raise DockError(f"нет файла рецептора {args.receptor}")
        device = pick_device(args.device, args.command, gpu)
        result["device"] = device
        log.write(f"=== {args.command}, устройство {device}, {time.strftime('%F %T')}\n")
        result.update(ENGINES[args.command](args, out, log, device))
        result["status"] = "ok"
    except DockError as e:
        result["error"] = str(e)
    except Exception as e:  # noqa: BLE001 — любая поломка должна попасть в result.json
        result["error"] = f"{type(e).__name__}: {e}"
        log.write(f"ОШИБКА: {type(e).__name__}: {e}\n")
    finally:
        result["duration_sec"] = round(time.time() - started, 1)
        (out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        log.close()

    print("RESULT_JSON=" + json.dumps(result, ensure_ascii=False))
    if result["status"] != "ok":
        print("Докинг не прошёл: " + str(result.get("error")), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
