# Образ для докинга: AutoDock Vina, DiffDock и PandaDock в одном контейнере.
#
# Базовый образ — CUDA 12.8 (меняется через ARG CUDA_IMAGE, годится любой более
# свежий тег nvidia/cuda с runtime+cudnn). Внутри два окружения micromamba:
#
#   dock      — Python 3.12, torch 2.9.1 (сборка под CUDA 12.8), vina, pandadock,
#               openbabel, rdkit; здесь же работает сам харнесс harness/dock.py;
#   diffdock  — Python 3.9, torch 1.13.1+cu117 и колёса PyG под него, как того
#               требует DiffDock.
#
# Почему два: DiffDock закреплён на torch 1.13.1, а PandaDock хочет torch>=2.
# В одном окружении это не живёт. Колёса cu117 работают на драйвере 12.8+,
# потому что внутри колеса свой рантайм CUDA, а драйвер обратно совместим.
#
# Сборка (на машине с GPU, GPU при сборке не нужен):
#   docker build -t ai-lab-dock:latest .
# Запуск:
#   docker run --rm --gpus all -v $PWD/work:/work ai-lab-dock:latest info

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04
FROM ${CUDA_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
# Коммит DiffDock: master на 2025-05-02. Тег v1.1.3 — та же ветка.
ARG DIFFDOCK_REF=85c49b60d3e0b0182a59ee43a34a6d7036981284
# Веса DiffDock кладём в образ, чтобы первый запуск не ходил в сеть.
# DOWNLOAD_MODELS=0 — собрать без весов, тогда DiffDock скачает их сам при
# первом запуске в /opt/diffdock/workdir (смонтируй туда том, иначе каждый
# контейнер будет качать заново).
ARG DOWNLOAD_MODELS=1
# Веса ESM2-650M (~2.6 ГБ) DiffDock использует на каждом прогоне.
ARG PREFETCH_ESM=1
# Под какие архитектуры GPU собирать, если что-то всё же придётся компилировать.
# 8.9 — Ada (RTX 4060/4090), 8.6 — Ampere, 9.0 — Hopper.
ARG TORCH_CUDA_ARCH_LIST="8.6;8.9;9.0"

ENV MAMBA_ROOT_PREFIX=/opt/micromamba \
    PATH=/opt/micromamba/bin:/opt/bin:$PATH \
    TORCH_HOME=/opt/caches/torch \
    HF_HOME=/opt/caches/hf \
    MPLCONFIGDIR=/tmp/mpl \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}

RUN apt-get update -y \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl bzip2 unzip git tini procps \
 && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------------ micromamba
RUN mkdir -p /opt/bin \
 && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C /opt/bin --strip-components=1 bin/micromamba \
 && micromamba --version

# ------------------------------------------------------------------ окружения
COPY env/dock.yml /opt/env/dock.yml
RUN micromamba create -y -f /opt/env/dock.yml && micromamba clean -afy

COPY env/diffdock.yml /opt/env/diffdock.yml
RUN micromamba create -y -f /opt/env/diffdock.yml && micromamba clean -afy

# ------------------------------------------------------------------ DiffDock
RUN git clone https://github.com/gcorso/DiffDock /opt/diffdock \
 && cd /opt/diffdock \
 && git checkout --detach ${DIFFDOCK_REF} \
 && rm -rf .git \
 && micromamba run -n diffdock python utils/precompute_series.py

# Веса модели: zip раскладывается в workdir/v1.1 (там score_model и
# confidence_model), именно этого пути ждёт default_inference_args.yaml.
RUN if [ "${DOWNLOAD_MODELS}" = "1" ]; then \
      mkdir -p /opt/diffdock/workdir/v1.1 \
      && curl -fsSL -o /tmp/diffdock_models.zip \
           https://github.com/gcorso/DiffDock/releases/download/v1.1/diffdock_models.zip \
      && unzip -q /tmp/diffdock_models.zip -d /opt/diffdock/workdir/v1.1 \
      && rm /tmp/diffdock_models.zip \
      && ls /opt/diffdock/workdir/v1.1; \
    else echo "веса DiffDock не кладём в образ"; fi

RUN if [ "${PREFETCH_ESM}" = "1" ]; then \
      mkdir -p ${TORCH_HOME} \
      && micromamba run -n diffdock python -c \
         "import esm; esm.pretrained.esm2_t33_650M_UR50D(); print('ESM2-650M готов')"; \
    else echo "веса ESM2 не кладём в образ"; fi

# ------------------------------------------------------------------ харнесс
COPY harness/ /opt/harness/
RUN chmod +x /opt/harness/dock /opt/harness/dock.py \
 && ln -s /opt/harness/dock /usr/local/bin/dock \
 && mkdir -p /opt/caches \
 && chmod -R a+rX /opt/harness /opt/diffdock /opt/caches

# Контейнер работает в /work: туда монтируется рабочая папка прогона.
# Пишем в неё от имени пользователя хоста: docker run --user $(id -u):$(id -g).
WORKDIR /work
VOLUME ["/work"]

LABEL org.opencontainers.image.title="ai-lab-dock" \
      org.opencontainers.image.description="AutoDock Vina + DiffDock + PandaDock для artificial_lab" \
      org.opencontainers.image.source="https://github.com/LeonidU/ai_lab_docker_harness"

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/dock"]
CMD ["info"]
