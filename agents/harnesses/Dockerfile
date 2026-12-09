FROM node:24.23.0-trixie-slim AS javascript
WORKDIR /opt/elt/javascript
COPY harnesses/package.json harnesses/package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund

FROM elt-swe-duckdb:latest AS toolchain
ARG TARGETARCH
COPY --from=javascript /usr/local/bin/node /usr/local/bin/node
COPY --from=javascript /opt/elt/javascript /opt/elt/javascript
ENV PATH=/opt/elt/javascript/node_modules/.bin:$PATH

# OpenCode v2 publishes the standalone CLI as a release binary.
RUN set -eux; \
    case "$TARGETARCH" in \
      arm64) asset=opencode-linux-arm64.tar.gz; digest=80cc40d5e38bdd55b70582cb640b94a2f66d336868d3683d1265304119df65b1 ;; \
      amd64) asset=opencode-linux-x64-baseline.tar.gz; digest=fea03236fe825c9fcdebe879dc227d88031580656769fb38742ccdd7cce90fa9 ;; \
      *) exit 1 ;; \
    esac; \
    curl --fail --location --silent --show-error --retry 3 \
      "https://github.com/anomalyco/opencode/releases/download/v2.4.6/$asset" -o /tmp/opencode.tar.gz; \
    printf '%s  /tmp/opencode.tar.gz\n' "$digest" | sha256sum --check; \
    mkdir /tmp/opencode-release; \
    tar -xzf /tmp/opencode.tar.gz -C /tmp/opencode-release; \
    install -m 755 "$(find /tmp/opencode-release -type f -name opencode -print -quit)" /usr/local/bin/opencode; \
    rm -rf /tmp/opencode.tar.gz /tmp/opencode-release

COPY harnesses/requirements.txt /opt/elt/harness-requirements.txt
RUN python -m venv /opt/elt/harness-python \
    && /opt/elt/harness-python/bin/pip install --no-cache-dir -r /opt/elt/harness-requirements.txt \
    && /opt/elt/harness-python/bin/pip check

COPY openhands/elt-swe-openhands/model_relay.py /opt/elt/model_relay.py

FROM toolchain
COPY harnesses/run.py /opt/elt/run_harness.py
