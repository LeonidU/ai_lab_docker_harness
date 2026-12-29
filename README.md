# ai_lab_docker_harness

Docker-образы для `artificial_lab`:

* **`ai-lab-dock`** ([`Dockerfile`](Dockerfile)) — докинг: **AutoDock Vina**,
  **DiffDock**, **PandaDock**. Вход `dock`.
* **`ai-lab-struct`** ([`Dockerfile.struct`](Dockerfile.struct)) — анализ
  структуры: **DSSP**, **FreeSASA**, **fpocket**, **US-align**, **Foldseek**,
  проверки геометрии в духе MolProbity. Вход `struct`, подробности
  [ниже](#образ-анализа-структуры-ai-lab-struct).

У образа докинга снаружи один вход — команда `dock`, которая принимает
рецептор, лиганд и бокс, а возвращает одинаковый JSON со списком поз и оценок,
каким бы движком ни считали.

```
docker build -t ai-lab-dock:latest .
docker run --rm --gpus all -v $PWD/work:/work ai-lab-dock:latest selftest
docker run --rm --gpus all -v $PWD/work:/work ai-lab-dock:latest \
    vina -r receptor.pdb -l "CCO" --center 10 20 30 --size 20 20 20
```

## Что внутри

Базовый образ — `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (меняется через
`--build-arg CUDA_IMAGE=...`, годится любой более свежий тег). Внутри два
окружения micromamba, потому что в одно эти пакеты не помещаются:

| Окружение  | Python | torch                   | Что в нём |
|------------|--------|-------------------------|-----------|
| `dock`     | 3.12   | 2.9.1 (сборка CUDA 12.8)| `vina` 1.2.7, `pandadock` 5.0.1, RDKit, Open Babel, Meeko, сам харнесс |
| `diffdock` | 3.9.18 | 1.13.1+cu117            | DiffDock (коммит `85c49b6`) и колёса PyG под этот torch |

DiffDock закреплён авторами на torch 1.13.1 и собранных под него
`torch-scatter`/`torch-cluster`/`torch-sparse` (на PyPI они лежат только
исходниками, поэтому берутся готовые колёса с `data.pyg.org`), а PandaDock хочет
`torch>=2`. Поэтому DiffDock живёт отдельно, и харнесс зовёт его через
`micromamba run -n diffdock`.

Колёса `cu117` нормально работают на драйвере под CUDA 12.8: внутри колеса свой
рантайм CUDA 11.7, а драйвер обратно совместим. Требование «CUDA 12.8 и новее»
относится к драйверу и базовому образу, а не к каждому пакету внутри.

Чего в образе нет: **openfold** и `fair-esm[esmfold]`. Они нужны DiffDock только
для входа `--protein_sequence` (фолдинг прямо внутри DiffDock) и требуют сборки
CUDA-ядер под 11.7. Харнесс такой вход не поддерживает — на вход подаётся
готовый PDB, что для нашей задачи и нужно. Эмбеддинги ESM2-650M, которые DiffDock
использует всегда, в образе есть.

## Сборка

```bash
docker build -t ai-lab-dock:latest .

# другой CUDA, без весов в образе, другие архитектуры GPU:
docker build -t ai-lab-dock:latest \
  --build-arg CUDA_IMAGE=nvidia/cuda:12.9.1-cudnn-runtime-ubuntu22.04 \
  --build-arg DOWNLOAD_MODELS=0 --build-arg PREFETCH_ESM=0 \
  --build-arg TORCH_CUDA_ARCH_LIST="8.9" .
```

Аргументы сборки:

- `CUDA_IMAGE` — базовый образ, по умолчанию CUDA 12.8.1 + cuDNN runtime.
- `DIFFDOCK_REF` — коммит DiffDock.
- `DOWNLOAD_MODELS=1` — положить веса DiffDock (~1 ГБ) в образ, чтобы первый
  запуск не ходил в сеть. С `0` DiffDock скачает их сам в
  `/opt/diffdock/workdir` при первом прогоне.
- `PREFETCH_ESM=1` — положить веса ESM2-650M (~2.6 ГБ) в образ.
- `TORCH_CUDA_ARCH_LIST` — архитектуры GPU (`8.9` — RTX 4060/4090, `8.6` —
  Ampere, `9.0` — Hopper).

GPU при сборке не нужен, нужна только сеть. Куда образ ходит при сборке:
`micro.mamba.pm`, `conda.anaconda.org`, `pypi.org`, `files.pythonhosted.org`,
`download.pytorch.org`, `data.pyg.org`, `github.com`,
`dl.fbaipublicfiles.com` (веса ESM2). Итоговый размер — около 20 ГБ с весами.

Сборка в этом репозитории ещё не проверялась на машине с GPU: образ собирается
у Леонида, а тесты (`pytest -q`) покрывают только логику харнесса и клиента,
которая работает без контейнера.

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
docker run --rm --gpus all -v $PWD/work:/work --user $(id -u):$(id -g) ai-lab-dock:latest \
  diffdock -r receptor.pdb -l ligand.sdf --samples 10
```

Лиганд — либо файл в `/work` (`.sdf`, `.mol`, `.mol2`, `.pdb`, `.pdbqt`), либо
строка SMILES: RDKit сам построит 3D-конформацию и оптимизирует её MMFF.
Рецептор — PDB (для Vina годится и готовый PDBQT; обычный PDB переводится в
PDBQT через Open Babel, `-xr`, заряды Gasteiger).

`--user $(id -u):$(id -g)` стоит добавлять всегда, иначе результаты в `work/`
окажутся собственностью root.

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

Отдельно: `--scoring vina\|vinardo\|ad4` у Vina (`ad4` требует заранее
посчитанных карт и из харнесса пока не настраивается), `--pandadock-scoring`,
`--n-chains`, `--rescoring mmgbsa` у PandaDock, `--samples`, `--batch-size`,
`--save-visualisation` у DiffDock.

### Видеопамять

Перед запуском харнесс смотрит, сколько свободно на карте: DiffDock просит
около 6 ГБ, PandaDock — около 2 ГБ. Если не хватает, в stderr уходит строка с
тем, сколько свободно и сколько нужно, и предложением уменьшить
`--samples`/`--n-chains`, пересчитать на CPU или арендовать GPU (vast.ai).
PandaDock в режиме `auto` при этом сам уходит на CPU, DiffDock — нет: на CPU он
считает часами, поэтому честнее попробовать GPU и упасть.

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
`diffdock_confidence` у DiffDock (больше — лучше). Позы всегда отсортированы по
рангу движка.

Коды возврата: `0` — успех, `1` — ошибка запуска или докинга, `2` — неверные
аргументы.

## Вызов из artificial_lab

В [`client/docking_image.py`](client/docking_image.py) лежит клиент на одной
стандартной библиотеке: он собирает `docker run`, переводит пути хоста в пути
внутри `/work` и разбирает `result.json`. Файл рассчитан на то, чтобы его
скопировать в `src/agentlab/tools/` и обернуть инструментом агента
(`dock.vina`, `dock.diffdock`, `dock.pandadock`).

```python
from pathlib import Path
from docking_image import DockingImage

image = DockingImage(work_dir=Path("runs/42/docking"))   # эта папка станет /work
print(image.info()["gpu"])

res = image.vina(receptor="receptor.pdb", ligand="CCO",
                 center=(10, 20, 30), size=(20, 20, 20))
best = res["poses"][0]["score"]

res = image.diffdock(receptor="receptor.pdb", ligand="ligand.sdf", samples=10)
```

Если движок не отработал, клиент бросает `DockingImageError` с текстом ошибки из
`result.json`, а предупреждения харнесса (в том числе про видеопамять)
пробрасывает в stderr, чтобы они попали и в терминал, и в журнал прогона.

## Образ анализа структуры: `ai-lab-struct`

Второй образ в этом же репозитории — [`Dockerfile.struct`](Dockerfile.struct).
Он отвечает на вопрос «что это вообще за структура» до того, как кто-то начнёт
строить гипотезы о том, как её чинить: вторичная структура, доступность
поверхности, карманы, геометрия, гомологи по укладке. Всё считается на CPU,
поэтому базовый образ обычный `ubuntu:22.04`, без CUDA и без torch.

| Инструмент | Версия | Зачем |
|------------|--------|-------|
| DSSP (`mkdssp`) | 4.6 | вторичная структура и абсолютная доступность каждого остатка |
| FreeSASA | 2.2 | площадь доступной поверхности: всего, по цепям, полярная/неполярная |
| fpocket | 4.2 | полости и карманы с оценкой druggability и списком выстилающих остатков |
| US-align / TM-align | 2024 | TM-score и RMSD относительно эталонной структуры |
| Foldseek | 11 | гомологи по укладке (база монтируется снаружи) |
| cctbx (`mmtbx.validation`) | 2026.11 | Рамачандран, ротамеры, C-beta, clashscore — проверки MolProbity |
| `probe`, `reduce` | 2.18, 4.15 | контакты и водороды для clashscore |
| gemmi, Biopython, pdb-tools, PROPKA | | разбор PDB/mmCIF, конвертации, pKa |

### Сборка

```bash
docker build -f Dockerfile.struct -t ai-lab-struct:latest .

# без MolProbity: образ меньше примерно на 1.5 ГБ, геометрия считается
# только быстрыми проверками
docker build -f Dockerfile.struct --build-arg WITH_CCTBX=0 -t ai-lab-struct:slim .

docker run --rm -v $PWD/work:/work ai-lab-struct:latest selftest
```

`selftest` проверяет, что каждый инструмент на месте и запускается, прогоняя
DSSP и FreeSASA на крошечном тестовом трипептиде. Отсутствие баз Foldseek и
сборка без cctbx самопроверку не роняют — про них печатается отдельная строка.

### Запуск

```bash
S="docker run --rm -v $PWD/work:/work ai-lab-struct:latest"

$S info                               # что в образе, какие базы видны
$S describe -s model.pdb --name af3   # полное досье одним вызовом
$S dssp     -s model.pdb              # только вторичная структура
$S sasa     -s model.pdb
$S pockets  -s model.pdb --min-score 0.2
$S geometry -s model.pdb
$S align    -s model.pdb --ref 5ylw.pdb
$S seq      -s model.pdb              # FASTA для запросов в UniProt/NCBI

# гомологи по укладке: базу монтируем отдельным томом
docker run --rm -v $PWD/work:/work -v /srv/foldseek:/databases:ro \
    ai-lab-struct:latest homologs -s model.pdb --db pdb
```

На вход идёт PDB, mmCIF или `.gz` — путь внутри `/work`. Базы Foldseek в образ
не кладутся (PDB — десятки гигабайт, AFDB — сотни); каталог с ними монтируется
в `/databases`, скачиваются они командой
`foldseek databases PDB /databases/pdb /databases/tmp`.

### Что считает `describe`

`describe` — то, ради чего образ и сделан: один вызов собирает досье о
структуре и кладёт его в `result.json`. Блоки считаются независимо, и упавший
инструмент не роняет всё досье, а попадает в `failed`.

* `composition` — цепи, длины, последовательности, нестандартные остатки,
  гетерогруппы; узнанные кофакторы и ионы (гем, FAD, NADP, Zn и так далее)
  выделены отдельно. Если их нет, в сводке так и написано: это апо-модель, и
  карман у неё может быть закрыт.
* `confidence` — pLDDT из B-факторов, среднее и медиана, доля остатков ниже 70
  и ниже 50, непрерывные неуверенные участки. Образ отличает pLDDT от честного
  B-фактора кристаллической структуры: у AlphaFold значение одинаково у всех
  атомов остатка, у кристалла — нет. Если это B-фактор, харнесс так и говорит и
  не делает вид, что знает доверие модели.
* `dssp` — доли спиралей, листов и петель, строка вторичной структуры,
  количество погружённых и экспонированных остатков, таблица по остаткам
  (`dssp_per_residue.tsv`) с ACC и RSA.
* `sasa` — площадь поверхности целиком и по цепям.
* `pockets` — карманы fpocket по убыванию druggability, с объёмом и остатками
  выстилки.
* `geometry` — клеши, разрывы цепи, цис-пептиды, неплоские омега-углы,
  недостающие тяжёлые атомы боковых цепей, а при сборке с cctbx ещё и
  Рамачандран, ротамеры, C-beta и clashscore. Водородные связи клешами не
  считаются: полярная пара дальше 2.3 Å — нормальная связь, а не столкновение.
* `summary` — те же факты короткими фразами по-русски (и копия в `dossier.md`).
  Это то, что агенту удобно положить себе в контекст, не разбирая JSON.

Контракт тот же, что у образа докинга: `<out>/result.json`, лог в
`<out>/struct.log`, последняя строка stdout — `RESULT_JSON=`, коды возврата
`0/1/2`, `result.json` пишется и при ошибке. Разница одна: **в stdout печатается
укороченная копия** — длинные таблицы (pLDDT по каждому остатку, строки DSSP,
все хиты Foldseek) заменяются счётчиком, чтобы они не занимали десятки тысяч
токенов в контексте агента. Полная версия всегда лежит в `result.json`.

### Вызов из artificial_lab

[`client/structure_image.py`](client/structure_image.py) устроен так же, как
клиент докинга: только стандартная библиотека, пути хоста переводятся в пути
внутри `/work`, результат читается из `result.json` (а не из укороченного
stdout).

```python
from pathlib import Path
from structure_image import StructureImage

image = StructureImage(work_dir=Path("runs/42/analysis"),
                       databases_dir=Path("/srv/foldseek"))

dossier = image.describe("model.pdb", name="af3")
for line in dossier["summary"]:
    print(line)

dossier["confidence"]["low_confidence_segments"]   # что чинить в первую очередь
dossier["pockets"]["pockets"][0]["residues"]       # чем выстлан главный карман

hits = image.homologs("model.pdb", db="pdb")["hits"]
```

## Разработка

```bash
pytest -q          # тесты харнесса и клиента, образы и GPU не нужны
```

Что проверяется без образа докинга: разбор аргументов, расчёт бокса по
эталонному лиганду, выбор устройства и предупреждение про видеопамять, запись
`result.json` при ошибке, сборка команды `docker run` в клиенте.

Что проверяется без образа анализа: разбор выводов DSSP, fpocket и US-align,
поиск неуверенных участков, таблица ожидаемых атомов, укорачивание stdout,
а на настоящей геометрии (нужны `gemmi` и `scipy`) — разбор PDB, поиск клешей и
разрывов цепи, двугранные углы, отличие pLDDT от B-фактора и обрезанные боковые
цепи.
