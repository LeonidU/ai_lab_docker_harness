"""Клиент образа анализа структуры для artificial_lab.

Как и docking_image.py — только стандартная библиотека, чтобы модуль можно
было просто скопировать в src/agentlab/tools/ и обернуть инструментом агента.

    from structure_image import StructureImage

    image = StructureImage(work_dir=Path("runs/42/analysis"))
    dossier = image.describe("model.pdb")
    dossier["summary"]                      # человеческие строки для контекста
    dossier["confidence"]["fraction_below_70"]
    dossier["pockets"]["pockets"][0]["residues"]

Пути структур указываются относительно work_dir: именно эта папка монтируется
в контейнер как /work. Базы Foldseek лежат отдельно и монтируются в /databases
(аргумент databases_dir).
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_IMAGE = os.environ.get("AI_LAB_STRUCT_IMAGE", "ai-lab-struct:latest")


class StructureImageError(RuntimeError):
    """Контейнер не запустился или анализ не прошёл."""


@dataclass
class StructureImage:
    """Запуск образа анализа структуры. Один экземпляр — одна рабочая папка."""

    work_dir: Path
    image: str = DEFAULT_IMAGE
    docker: str = "docker"
    databases_dir: Path | None = None   # каталог с базами Foldseek
    timeout: float = 6 * 3600
    extra_run_args: list[str] = field(default_factory=list)
    user: str | None = field(default_factory=lambda: f"{os.getuid()}:{os.getgid()}"
                             if hasattr(os, "getuid") else None)

    # --------------------------------------------------------------- анализы

    def describe(self, structure: str, *, name: str = "model", pockets: bool = True,
                 molprobity: bool = True, top_pockets: int = 10) -> dict:
        """Полное досье: состав, pLDDT, DSSP, SASA, карманы, геометрия."""
        args = ["describe", *self._common(structure, name),
                "--top-pockets", str(top_pockets)]
        if not pockets:
            args.append("--no-pockets")
        if not molprobity:
            args.append("--no-molprobity")
        return self.run(args, name=name)

    def seq(self, structure: str, *, name: str = "model") -> dict:
        return self.run(["seq", *self._common(structure, name)], name=name)

    def dssp(self, structure: str, *, name: str = "model") -> dict:
        return self.run(["dssp", *self._common(structure, name)], name=name)

    def sasa(self, structure: str, *, name: str = "model", hetatm: bool = True) -> dict:
        args = ["sasa", *self._common(structure, name)]
        if not hetatm:
            args.append("--no-hetatm")
        return self.run(args, name=name)

    def pockets(self, structure: str, *, name: str = "model", min_score: float = 0.0,
                top_pockets: int = 10) -> dict:
        return self.run(["pockets", *self._common(structure, name),
                         "--min-score", str(min_score),
                         "--top-pockets", str(top_pockets)], name=name)

    def geometry(self, structure: str, *, name: str = "model",
                 molprobity: bool = True) -> dict:
        args = ["geometry", *self._common(structure, name)]
        if not molprobity:
            args.append("--no-molprobity")
        return self.run(args, name=name)

    def align(self, structure: str, reference: str, *, name: str = "model",
              tool: str = "auto") -> dict:
        return self.run(["align", *self._common(structure, name),
                         "--ref", self._in_work(reference), "--tool", tool], name=name)

    def homologs(self, structure: str, *, db: str = "pdb", name: str = "model",
                 max_seqs: int = 50, evalue: float = 1e-3,
                 threads: int | None = None) -> dict:
        if self.databases_dir is None:
            raise StructureImageError(
                "для поиска гомологов нужен каталог с базами Foldseek: "
                "StructureImage(..., databases_dir=Path('/srv/foldseek'))")
        args = ["homologs", *self._common(structure, name), "--db", db,
                "--max-seqs", str(max_seqs), "--evalue", str(evalue)]
        if threads:
            args += ["--threads", str(threads)]
        return self.run(args, name=name)

    def info(self) -> dict:
        return json.loads(self._docker_run(["info"]))

    def selftest(self) -> str:
        return self._docker_run(["selftest"])

    # ------------------------------------------------------------- внутреннее

    def _common(self, structure: str, name: str) -> list[str]:
        return ["--structure", self._in_work(structure), "--name", name,
                "--out", f"/work/analysis/{name}"]

    def _in_work(self, path: str) -> str:
        """Путь на хосте -> путь внутри контейнера."""
        p = Path(path)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(self.work_dir.resolve())
            except ValueError as e:
                raise StructureImageError(
                    f"{p} лежит вне рабочей папки {self.work_dir}: "
                    "контейнер его не увидит") from e
            return f"/work/{rel}"
        return f"/work/{p.as_posix()}"

    def _docker_run(self, args: Iterable[str]) -> str:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        cmd = [self.docker, "run", "--rm", "-v", f"{self.work_dir.resolve()}:/work"]
        if self.databases_dir is not None:
            cmd += ["-v", f"{Path(self.databases_dir).resolve()}:/databases:ro"]
        if self.user:
            cmd += ["--user", self.user]
        cmd += self.extra_run_args + [self.image, *args]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, timeout=self.timeout)
        if proc.stderr:
            print(proc.stderr, end="")
        if proc.returncode != 0 and not proc.stdout:
            raise StructureImageError(
                f"docker run вернул {proc.returncode}: {proc.stderr.strip()[-500:]}")
        return proc.stdout

    def run(self, args: list[str], name: str) -> dict:
        """Запустить анализ и вернуть result.json разобранным.

        Сначала читаем файл на диске: в stdout контейнер печатает укороченную
        копию (без таблиц по каждому остатку), а в файле лежит всё целиком.
        """
        stdout = self._docker_run(args)
        result_file = self.work_dir / "analysis" / name / "result.json"
        if result_file.exists():
            result = json.loads(result_file.read_text())
        else:
            for line in reversed(stdout.splitlines()):
                if line.startswith("RESULT_JSON="):
                    result = json.loads(line[len("RESULT_JSON="):])
                    break
            else:
                raise StructureImageError(
                    f"контейнер не вернул результат; вывод: {stdout.strip()[-500:]}")
        if result.get("status") != "ok":
            raise StructureImageError(f"{result.get('analysis')}: {result.get('error')}")
        result["host_out_dir"] = str(self.work_dir / "analysis" / name)
        return result
