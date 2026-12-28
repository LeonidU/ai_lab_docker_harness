# Основной образ: AutoDock Vina и PandaDock на свежем стеке.
#
# Базовый образ — CUDA 12.8 (меняется через ARG CUDA_IMAGE, годится любой более
# свежий тег nvidia/cuda с runtime+cudnn). Внутри одно окружение micromamba
# `dock`: Python 3.12, torch 2.9.1 (сборка под CUDA 12.8), vina, pandadock,
# RDKit, Open Babel, Meeko и сам харнесс.
#
# DiffDock и NeuralPLexer сюда не входят: оба закреплены авторами на torch
# 1.13.1 + CUDA 11.7 и тянут за собой openfold и pytorch3d, которые надо
# компилировать под этот торч. Для них есть Dockerfile.diffdock и
# Dockerfile.neuralplexer — отдельные образы с тем же харнессом и тем же
# контрактом по JSON.
#
# Сборка (GPU при сборке не нужен):
#   docker build -t ai-lab-dock:latest .
# Запуск:
#   docker run --rm --gpus all -v $PWD/work:/work ai-lab-dock:latest info

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04
FROM ${CUDA_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive

ENV MAMBA_ROOT_PREFIX=/opt/micromamba \
    PATH=/opt/bin:$PATH \
    DOCK_ENGINES=vina,pandadock \
    TORCH_HOME=/opt/caches/torch \
    MPLCONFIGDIR=/tmp/mpl \
    PYTHONUNBUFFERED=1

RUN apt-get update -y \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl bzip2 unzip git tini procps \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/bin \
 && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C /opt/bin --strip-components=1 bin/micromamba \
 && micromamba --version

COPY env/dock.yml /opt/env/dock.yml
RUN micromamba create -y -f /opt/env/dock.yml && micromamba clean -afy

COPY harness/ /opt/harness/
RUN chmod +x /opt/harness/dock /opt/harness/dock.py \
 && ln -s /opt/harness/dock /usr/local/bin/dock \
 && mkdir -p /opt/caches \
 && chmod -R a+rX /opt/harness /opt/caches

# Контейнер работает в /work: туда монтируется рабочая папка прогона.
# Пишем в неё от имени пользователя хоста: docker run --user $(id -u):$(id -g).
WORKDIR /work
VOLUME ["/work"]

LABEL org.opencontainers.image.title="ai-lab-dock" \
      org.opencontainers.image.description="AutoDock Vina + PandaDock для artificial_lab" \
      org.opencontainers.image.source="https://github.com/LeonidU/ai_lab_docker_harness"

ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/dock"]
CMD ["info"]
