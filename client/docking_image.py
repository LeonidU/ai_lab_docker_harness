"""Клиент образа для artificial_lab: собрать `docker run` и разобрать результат.

Модуль нарочно без зависимостей — только стандартная библиотека, чтобы его можно
было просто скопировать (или вендорить) в src/agentlab/tools/ и обернуть
инструментом агента.

    from docking_image import DockingImage

    image = DockingImage(work_dir=Path("runs/42/docking"))
    res = image.vina(receptor="receptor.pdb", ligand="CCO",
                     center=(10, 20, 30), size=(20, 20, 20))
    res["poses"][0]["score"]   # -8.4

Пути рецептора и лиганда указываются относительно work_dir: именно эта папка
монтируется в контейнер как /work. Абсолютный путь внутрь work_dir тоже годится.

Образов три, и клиент сам выбирает нужный: `ai-lab-dock` (Vina и PandaDock),
`ai-lab-diffdock` и `ai-lab-neuralplexer`. DiffDock и NeuralPLexer вынесены в
свои образы, потому что закреплены на старом torch с CUDA 11.7. Имена образов
переопределяются полями `image`, `diffdock_image`, `neuralplexer_image` или
переменными окружения AI_LAB_DOCK_IMAGE, AI_LAB_DIFFDOCK_IMAGE,
AI_LAB_NEURALPLEXER_IMAGE.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_IMAGE = os.environ.get("AI_LAB_DOCK_IMAGE", "ai-lab-dock:latest")
DEFAULT_DIFFDOCK_IMAGE = os.environ.get("AI_LAB_DIFFDOCK_IMAGE", "ai-lab-diffdock:latest")
DEFAULT_NEURALPLEXER_IMAGE = os.environ.get("AI_LAB_NEURALPLEXER_IMAGE",
                                            "ai-lab-neuralplexer:latest")


class DockingImageError(RuntimeError):
    """Контейнер не запустился или докинг не прошёл."""


@dataclass
class DockingImage:
    """Запуск образа с докерами. Один экземпляр — одна рабочая папка прогона."""

    work_dir: Path
    image: str = DEFAULT_IMAGE
    diffdock_image: str = DEFAULT_DIFFDOCK_IMAGE
    neuralplexer_image: str = DEFAULT_NEURALPLEXER_IMAGE
    # Папка с весами NeuralPLexer (с Zenodo): монтируется только в его образ.
    neuralplexer_models: Path | None = None
    gpus: str | None = "all"          # None — считать на CPU
    docker: str = "docker"
    timeout: float = 24 * 3600
    extra_run_args: list[str] = field(default_factory=list)
    # Контейнер пишет в /work от имени текущего пользователя, иначе результаты
    # окажутся собственностью root.
    user: str | None = field(default_factory=lambda: f"{os.getuid()}:{os.getgid()}"
                             if hasattr(os, "getuid") else None)

    # ------------------------------------------------------------- движки

    def vina(self, receptor: str, ligand: str, *, center: Sequence[float] | None = None,
             size: Sequence[float] | None = None, autobox_ligand: str | None = None,
             poses: int = 9, exhaustiveness: int = 16, scoring: str = "vina",
             name: str = "complex", **kw: Any) -> dict:
        args = ["vina", *self._common(receptor, ligand, name, **kw),
                "--poses", str(poses), "--exhaustiveness", str(exhaustiveness),
                "--scoring", scoring]
        args += self._box(center, size, autobox_ligand)
        return self.run(args, name=name)

    def pandadock(self, receptor: str, ligand: str, *, center: Sequence[float] | None = None,
                  size: Sequence[float] | None = None, autobox_ligand: str | None = None,
                  poses: int = 9, device: str = "auto", scoring: str = "vina",
                  n_chains: int = 512, name: str = "complex", **kw: Any) -> dict:
        args = ["pandadock", *self._common(receptor, ligand, name, device=device, **kw),
                "--poses", str(poses), "--pandadock-scoring", scoring,
                "--n-chains", str(n_chains)]
        args += self._box(center, size, autobox_ligand)
        return self.run(args, name=name)

    def diffdock(self, receptor: str, ligand: str, *, samples: int = 10,
                 batch_size: int = 10, device: str = "auto", name: str = "complex",
                 **kw: Any) -> dict:
        args = ["diffdock", *self._common(receptor, ligand, name, device=device, **kw),
                "--samples", str(samples), "--batch-size", str(batch_size)]
        return self.run(args, name=name)

    def neuralplexer(self, receptor: str, ligand: str, *, samples: int = 16,
                     chunk_size: int = 4, num_steps: int = 40, template: str | None = None,
                     checkpoint: str | None = None, device: str = "auto",
                     name: str = "complex", **kw: Any) -> dict:
        args = ["neuralplexer", *self._common(receptor, ligand, name, device=device, **kw),
                "--samples", str(samples), "--chunk-size", str(chunk_size),
                "--num-steps", str(num_steps)]
        if template:
            args += ["--template", self._in_work(template)]
        if checkpoint:
            args += ["--checkpoint", self._in_work(checkpoint)]
        return self.run(args, name=name)

    def info(self, engine: str = "vina") -> dict:
        """Что в образе этого движка: версии, веса, GPU."""
        return json.loads(self._docker_run(["info"], engine=engine))

    def selftest(self, engine: str = "vina") -> str:
        return self._docker_run(["selftest"], engine=engine)

    # ------------------------------------------------------------- внутреннее

    def _common(self, receptor: str, ligand: str, name: str, *,
                device: str = "auto", seed: int | None = None,
                cpu: int | None = None) -> list[str]:
        args = ["--receptor", self._in_work(receptor), "--ligand", self._maybe_path(ligand),
                "--name", name, "--out", f"/work/results/{name}", "--device", device]
        if seed is not None:
            args += ["--seed", str(seed)]
        if cpu is not None:
            args += ["--cpu", str(cpu)]
        return args

    def _box(self, center, size, autobox_ligand) -> list[str]:
        if center is not None and size is not None:
            return ["--center", *[str(c) for c in center], "--size", *[str(s) for s in size]]
        if autobox_ligand:
            return ["--autobox-ligand", self._in_work(autobox_ligand)]
        raise DockingImageError("нужен бокс: center+size либо autobox_ligand")

    def _in_work(self, path: str) -> str:
        """Путь на хосте -> путь внутри контейнера."""
        p = Path(path)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(self.work_dir.resolve())
            except ValueError as e:
                raise DockingImageError(
                    f"{p} лежит вне рабочей папки {self.work_dir}: контейнер его не увидит") from e
            return f"/work/{rel}"
        return f"/work/{p.as_posix()}"

    def _maybe_path(self, ligand: str) -> str:
        """Лиганд может быть и SMILES — такую строку не трогаем."""
        candidate = self.work_dir / ligand if not Path(ligand).is_absolute() else Path(ligand)
        return self._in_work(ligand) if candidate.exists() else ligand

    def image_for(self, engine: str) -> str:
        return {"diffdock": self.diffdock_image,
                "neuralplexer": self.neuralplexer_image}.get(engine, self.image)

    def _docker_run(self, args: Iterable[str], engine: str | None = None) -> str:
        args = list(args)
        engine = engine or args[0]
        self.work_dir.mkdir(parents=True, exist_ok=True)
        cmd = [self.docker, "run", "--rm",
               "-v", f"{self.work_dir.resolve()}:/work"]
        if engine == "neuralplexer" and self.neuralplexer_models:
            cmd += ["-v", f"{Path(self.neuralplexer_models).resolve()}:/opt/neuralplexer/models:ro"]
        if self.gpus:
            cmd += ["--gpus", self.gpus]
        if self.user:
            cmd += ["--user", self.user]
        cmd += self.extra_run_args + [self.image_for(engine), *args]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, timeout=self.timeout)
        if proc.stderr:
            # Предупреждения харнесса (мало видеопамяти и прочее) не прячем:
            # они нужны и в журнале прогона, и в терминале.
            print(proc.stderr, end="")
        if proc.returncode != 0 and not proc.stdout:
            raise DockingImageError(
                f"docker run вернул {proc.returncode}: {proc.stderr.strip()[-500:]}")
        return proc.stdout

    def run(self, args: list[str], name: str) -> dict:
        """Запустить движок и вернуть result.json разобранным."""
        stdout = self._docker_run(args)
        for line in reversed(stdout.splitlines()):
            if line.startswith("RESULT_JSON="):
                result = json.loads(line[len("RESULT_JSON="):])
                break
        else:
            result_file = self.work_dir / "results" / name / "result.json"
            if not result_file.exists():
                raise DockingImageError(
                    f"контейнер не вернул результат; вывод: {stdout.strip()[-500:]}")
            result = json.loads(result_file.read_text())
        if result.get("status") != "ok":
            raise DockingImageError(f"{result.get('engine')}: {result.get('error')}")
        result["host_out_dir"] = str(self.work_dir / "results" / name)
        return result
