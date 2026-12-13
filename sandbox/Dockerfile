FROM python:3.11.15-slim-trixie
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 HOME=/tmp/home MPLBACKEND=Agg BROWSER_PATH=/usr/bin/chromium
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get -o Acquire::Retries=4 -o Acquire::https::Timeout=120 update --error-on=any \
    && apt-get -o Acquire::Retries=4 -o Acquire::https::Timeout=120 install -y --no-install-recommends \
    libreoffice-impress libreoffice-writer poppler-utils chromium \
    fonts-liberation2 fonts-noto-cjk fonts-crosextra-carlito fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 --retries 5 python-pptx==1.0.2 "matplotlib>=3.9,<4" "pandas>=2.2,<3" \
    "pillow>=11,<13" "jinja2>=3.1,<4" "playwright>=1.50,<2" "plotly>=6.1.1,<7" "kaleido>=1,<2"
WORKDIR /workspace
USER 10001:10001
ENTRYPOINT ["python", "-I", "-B"]
