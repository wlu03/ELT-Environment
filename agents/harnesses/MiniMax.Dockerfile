FROM node:24.23.0-trixie-slim AS minimax
WORKDIR /opt/elt/minimax
COPY minimax-code/package.json minimax-code/package-lock.json ./
RUN npm ci --omit=dev --include=optional --no-audit --no-fund

FROM elt-duckdb-shortlist:20261208
COPY --from=minimax /opt/elt/minimax /opt/elt/minimax
ENV PATH=/opt/elt/minimax/node_modules/.bin:$PATH
COPY run.py /opt/elt/run_harness.py
RUN mcode --version
# 0.8.5 caps compactionTriggerAt at its default, even when configured higher.
# Disable only the automatic decision, including overflow recovery.
RUN python - <<'PY'
from pathlib import Path
root=Path("/opt/elt/minimax/node_modules/@minimax-ai/code/chunks")
old="shouldStart:e.recovery!==void 0||s.inputTokens>o||!gb(e.model)&&j9c(e,s.serializedBytes)"
paths=[p for p in root.glob("*.js") if old in p.read_text()]
assert len(paths)==1
p=paths[0]
text=p.read_text()
assert text.count(old)==1
p.write_text(text.replace(old,"shouldStart:false"))
PY
RUN mcode --version
