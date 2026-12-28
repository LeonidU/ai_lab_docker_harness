# ai_lab_docker_harness

Docker-образы с докерами для `artificial_lab`: **AutoDock Vina**, **PandaDock**,
**DiffDock** и **NeuralPLexer**. Снаружи у всех один и тот же вход — команда
`dock`, которая принимает рецептор, лиганд и бокс, а возвращает одинаковый JSON
со списком поз и оценок, каким бы движком ни считали.

```
docker build -t ai-lab-dock:latest .
docker run --rm --gpus all -v $PWD/work:/work ai-lab-dock:latest selftest
docker run --rm --gpus all -v $PWD/work:/work ai-lab-dock:latest \
    vina -r receptor.pdb -l "CCO" --center 10 20 30 --size 20 20 20
```

## Три образа и почему их три

| Образ | Dockerfile | Движки | База | torch |
|---|---|---|---|---|
| `ai-lab-dock` | `Dockerfile` | `vina`, `pandadock` | CUDA 12.8.1 + cuDNN | 2.9.1 (CUDA 12.8) |
| `ai-lab-diffdock` | `Dockerfile.diffdock` | `diffdock` | CUDA 12.8.1 + cuDNN | 1.13.1+cu117 |
| `ai-lab-neuralplexer` | `Dockerfile.neuralplexer` | `neuralplexer` | CUDA 11.7.1 devel | 1.13.1+cu117 |

DiffDock и NeuralPLexer закреплены авторами на torch 1.13.1 с CUDA 11.7, а
PandaDock требует `torch>=2` — в одном окружении это не живёт. У DiffDock
компилировать нечего (колёса torch и PyG берутся готовыми), поэтому его образ
стоит на свежей базе CUDA 12.8: внутри колеса свой рантайм CUDA 11.7, а драйвер
обратно совместим. NeuralPLexer дополнительно требует **openfold** и
**pytorch3d**, а их надо собирать тем же nvcc, под который собран торч, поэтому
у него база — CUDA 11.7 devel. Готовый образ при этом нормально работает на
драйвере CUDA 12.8+.

Требование «CUDA 12.8 и новее» относится к драйверу и к основному образу, а не к
каждому пакету внутри.

Чего нет в образе DiffDock: openfold и `fair-esm[esmfold]`. Они нужны только для
входа `--protein_sequence` (фолдинг прямо внутри DiffDock) и требуют сборки
CUDA-ядер под 11.7. Харнесс такой вход не поддерживает — на вход подаётся готовый
PDB. Эмбеддинги ESM2-650M, которые DiffDock и NeuralPLexer используют всегда, в
образах есть.

## Сборка

```bash
docker build -t ai-lab-dock:latest .
docker build -f Dockerfile.diffdock -t ai-lab-diffdock:latest .
docker build -f Dockerfile.neuralplexer -t ai-lab-neuralplexer:latest .

# другой CUDA, без весов в образе, другие архитектуры GPU:
docker build -t ai-lab-dock:latest \
  --build-arg CUDA_IMAGE=nvidia/cuda:12.9.1-cudnn-runtime-ubuntu22.04 .
docker build -f Dockerfile.diffdock -t ai-lab-diffdock:latest \
  --build-arg DOWNLOAD_MODELS=0 --build-arg PREFETCH_ESM=0 .
docker build -f Dockerfile.neuralplexer -t ai-lab-neuralplexer:latest \
  --build-arg TORCH_CUDA_ARCH_LIST="8.9" .
```

Аргументы сборки:

- `CUDA_IMAGE` — базовый образ.
- `DIFFDOCK_REF`, `NEURALPLEXER_REF`, `OPENFOLD_REF` — коммиты исходников.
- `DOWNLOAD_MODELS=1` (DiffDock) — положить веса (~1 ГБ) в образ, чтобы первый
  запуск не ходил в сеть. С `0` DiffDock скачает их сам в
  `/opt/diffdock/workdir` при первом прогоне.
- `PREFETCH_ESM=1` — положить веса ESM2-650M (~2.6 ГБ) в образ.
- `TORCH_CUDA_ARCH_LIST` (NeuralPLexer) — архитектуры GPU для сборки расширений:
  `8.9` — RTX 4060/4090, `8.6` — Ampere. CUDA 11.7 новее Ada не умеет, Hopper
  (`9.0`) в этот образ добавить нельзя.

GPU при сборке не нужен, нужна только сеть. Куда образы ходят при сборке:
`micro.mamba.pm`, `conda.anaconda.org`, `pypi.org`, `files.pythonhosted.org`,
`download.pytorch.org`, `data.pyg.org`, `github.com`, `dl.fbaipublicfiles.com`
(веса ESM2). Размер: основной образ около 8 ГБ, DiffDock около 12 ГБ,
NeuralPLexer около 15 ГБ. Сборка NeuralPLexer самая долгая — в ней собираются
openfold и pytorch3d.

### Веса NeuralPLexer

Чекпойнты лежат на Zenodo ([10.5281/zenodo.10373581](https://doi.org/10.5281/zenodo.10373581))
под лицензией **CC BY-NC-SA 4.0 — только некоммерческое использование**, поэтому
в образ они не кладутся. Скачай архив и смонтируй папку `models`:

```bash
docker run --rm --gpus all \
  -v $PWD/work:/work \
  -v /data/neuralplexer/models:/opt/neuralplexer/models:ro \
  ai-lab-neuralplexer:latest \
  neuralplexer -r receptor.pdb -l ligand.sdf --samples 16
```

Либо положи чекпойнт внутрь рабочей папки и передай `--checkpoint`. Если
чекпойнта нет, харнесс скажет об этом прямо, а не упадёт где-то внутри модели.

## Запуск

Контейнер работает в `/work` — туда монтируется рабочая папка прогона. Все пути
в аргументах указываются внутри `/work`, наружу контейнер не смотрит.

```bash
mkdir -p work && cp receptor.pdb ligand.sdf work/

# что в образе и виден ли GPU
docker run --rm --gpus all -v $PWD/work:/work ai-lab-dock:latest info

# Vina: быстрый CPU-докинг в заданный бокс
docker run --rm -v $PWD/work:/work --user $(id -u):$(id -g) ai-lab-dock:latest \
  vina -r receptor.pdb -l ligand.sdf --center 10 20 30 --size 20 20 20 \
       --exhaustiveness 16 --poses 9

# PandaDock на GPU, бокс по известной позе эталонного лиганда
docker run --rm --gpus all -v $PWD/work:/work --user $(id -u):$(id -g) ai-lab-dock:latest \
  pandadock -r receptor.pdb -l "CC(=O)Oc1ccccc1C(=O)O" \
            --autobox-ligand reference.pdb --device cuda

# DiffDock: бокс не нужен, карман ищет сам
docker run --rm --gpus all -v $PWD/work:/work --user $(id -u):$(id -g) \
  ai-lab-diffdock:latest diffdock -r receptor.pdb -l ligand.sdf --samples 10

# NeuralPLexer: генерирует комплекс целиком, вместе с конформацией белка
docker run --rm --gpus all -v $PWD/work:/work -v /data/npx/models:/opt/neuralplexer/models:ro \
  --user $(id -u):$(id -g) ai-lab-neuralplexer:latest \
  neuralplexer -r receptor.pdb -l ligand.sdf --samples 16 --chunk-size 4
```

Лиганд — либо файл в `/work` (`.sdf`, `.mol`, `.mol2`, `.pdb`, `.pdbqt`), либо
строка SMILES: RDKit сам построит 3D-конформацию и оптимизирует её MMFF.
Рецептор — PDB (для Vina годится и готовый PDBQT; обычный PDB переводится в
PDBQT через Open Babel, `-xr`, заряды Gasteiger).

`--user $(id -u):$(id -g)` стоит добавлять всегда, иначе результаты в `work/`
окажутся собственностью root.

Движок не из этого образа (например, `diffdock` в основном) даёт понятную
ошибку со списком доступных движков: какие работают, образ знает из переменной
`DOCK_ENGINES`.

### Общие ключи

| Ключ | Что делает |
|---|---|
| `-r/--receptor`, `-l/--ligand` | рецептор и лиганд (путь внутри `/work` или SMILES) |
| `-o/--out` | папка результата, по умолчанию `/work/results/<name>` |
| `--name` | имя комплекса в результатах |
| `--device auto\|cuda\|cpu` | `auto` — GPU, если он виден и памяти хватает |
| `--center X Y Z`, `--size X Y Z` | бокс (Vina, PandaDock) |
| `--autobox-ligand файл`, `--autobox-pad` | бокс по координатам эталонного лиганда |
| `--poses`, `--exhaustiveness`, `--seed`, `--cpu` | параметры поиска |

Отдельно по движкам: `--scoring vina|vinardo|ad4` у Vina (`ad4` требует заранее
посчитанных карт и из харнесса пока не настраивается); `--pandadock-scoring`,
`--n-chains`, `--rescoring mmgbsa` у PandaDock; `--samples`, `--batch-size`,
`--save-visualisation` у DiffDock; `--samples`, `--chunk-size`, `--num-steps`,
`--sampler`, `--checkpoint`, `--template` у NeuralPLexer.

### Видеопамять

Перед запуском харнесс смотрит, сколько свободно на карте: NeuralPLexer просит
около 8 ГБ, DiffDock — около 6 ГБ, PandaDock — около 2 ГБ. Если не хватает, в
stderr уходит строка с тем, сколько свободно и сколько нужно, и предложением
уменьшить `--samples`/`--chunk-size`/`--n-chains`, пересчитать на CPU или
арендовать GPU (vast.ai). PandaDock в режиме `auto` при этом сам уходит на CPU,
а DiffDock и NeuralPLexer — нет: на CPU они считают часами, поэтому честнее
попробовать GPU и упасть.

## Что возвращается

Результат — `<out>/result.json`, он же печатается последней строкой stdout с
префиксом `RESULT_JSON=`. Полный лог всех команд — `<out>/dock.log`. Файл
пишется и при ошибке, со `status: "error"` и текстом в поле `error`.

```json
{
  "engine": "vina",
  "name": "complex",
  "status": "ok",
  "device": "cpu",
  "poses": [
    {"rank": 1, "score": -8.4, "score_kind": "affinity_kcal_mol",
     "file": "poses.pdbqt", "model": 1}
  ],
  "box": {"center": [10.0, 20.0, 30.0], "size": [20.0, 20.0, 20.0]},
  "files": {"poses_pdbqt": "poses.pdbqt", "poses_sdf": "poses.sdf"},
  "params": {"scoring": "vina", "exhaustiveness": 16, "n_poses": 9},
  "gpu": {"available": true, "name": "NVIDIA GeForce RTX 4060", "free_gb": 7.1},
  "duration_sec": 41.2,
  "log": "dock.log"
}
```

`score_kind` у движков разный и сравнивать числа между ними напрямую нельзя:
`affinity_kcal_mol` у Vina (меньше — лучше), `pandadock_score` у PandaDock,
`diffdock_confidence` у DiffDock (больше — лучше), `neuralplexer_plddt` у
NeuralPLexer (больше — лучше). Позы всегда отсортированы по рангу движка. У
NeuralPLexer у каждой позы есть ещё `receptor_file` — конформация белка для этой
же позы, потому что он предсказывает комплекс целиком.

Коды возврата: `0` — успех, `1` — ошибка запуска или докинга, `2` — неверные
аргументы.

## Вызов из artificial_lab

В [`client/docking_image.py`](client/docking_image.py) лежит клиент на одной
стандартной библиотеке: он собирает `docker run`, сам выбирает нужный образ для
движка, переводит пути хоста в пути внутри `/work` и разбирает `result.json`.
Файл рассчитан на то, чтобы его скопировать в `src/agentlab/tools/` и обернуть
инструментом агента.

```python
from pathlib import Path
from docking_image import DockingImage

image = DockingImage(work_dir=Path("runs/42/docking"),          # эта папка станет /work
                     neuralplexer_models=Path("/data/npx/models"))
print(image.info()["gpu"])

res = image.vina(receptor="receptor.pdb", ligand="CCO",
                 center=(10, 20, 30), size=(20, 20, 20))
best = res["poses"][0]["score"]

res = image.diffdock(receptor="receptor.pdb", ligand="ligand.sdf", samples=10)
res = image.neuralplexer(receptor="receptor.pdb", ligand="ligand.sdf", samples=16)
```

Имена образов переопределяются полями `image`, `diffdock_image`,
`neuralplexer_image` или переменными окружения `AI_LAB_DOCK_IMAGE`,
`AI_LAB_DIFFDOCK_IMAGE`, `AI_LAB_NEURALPLEXER_IMAGE`.

Если движок не отработал, клиент бросает `DockingImageError` с текстом ошибки из
`result.json`, а предупреждения харнесса (в том числе про видеопамять)
пробрасывает в stderr, чтобы они попали и в терминал, и в журнал прогона.

## Разработка

```bash
pytest -q          # тесты харнесса и клиента, образы и GPU не нужны
```

Что проверяется без образа: разбор аргументов, расчёт бокса по эталонному
лиганду, выбор устройства и предупреждение про видеопамять, ошибка при вызове
движка не из этого образа, запись `result.json` при ошибке, выбор образа и
сборка команды `docker run` в клиенте.

Сборка образов в этой среде не проверялась: ни демона Docker, ни GPU тут нет.
