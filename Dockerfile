FROM ubuntu:22.04
ARG DEBIAN_FRONTEND=noninteractive TZ=Asia/Seoul
RUN apt-get update && apt-get install -y software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update 
RUN apt-get install -yq \
    python3.12-full \
    python3.12-venv \
    python3-pip \
    tmux \
    vim \
    curl \
    git
RUN python3.12 -m venv /opt/venv && \
    /opt/venv/bin/pip install --upgrade pip
ENV PATH="/opt/venv/bin:$PATH"
RUN ln -s /usr/bin/python3.12 /usr/bin/python
RUN apt-get update \
        && apt-get install -y --no-install-recommends \
        locales tzdata fonts-noto-cjk ca-certificates \
        && sed -i 's/# *ko_KR.UTF-8 UTF-8/ko_KR.UTF-8 UTF-8/' /etc/locale.gen \
        && locale-gen \
        && update-locale LANG=ko_KR.UTF-8 LC_ALL=ko_KR.UTF-8 \
        && ln -snf /usr/share/zoneinfo/Asia/Seoul /etc/localtime \
        && echo "Asia/Seoul" > /etc/timezone \
        && rm -rf /var/lib/apt/lists/*
ENV LANG=ko_KR.UTF-8 \
    LC_ALL=ko_KR.UTF-8 \
    LANGUAGE=ko_KR:ko \
    TZ=Asia/Seoul
    
ENV HF_DATASETS_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_DISABLE_CERTIFICATE_VERIFICATION=1

WORKDIR /workspace
RUN pip install uv
COPY . /workspace/
RUN uv pip install -e .
RUN uv pip install datasets==3.6.0
COPY hf_home/ /workspace/hf_home/
ENV HF_HOME=/workspace/hf_home
# RUN chmod +x /workspace/run.sh
# ENTRYPOINT ["/workspace/run.sh"]
