FROM node:24.23.0-trixie-slim AS minimax
WORKDIR /opt/elt/minimax
COPY minimax-code/package.json minimax-code/package-lock.json ./
RUN npm ci --omit=dev --include=optional --no-audit --no-fund

FROM elt-duckdb-shortlist:20261208
COPY --from=minimax /opt/elt/minimax /opt/elt/minimax
ENV PATH=/opt/elt/minimax/node_modules/.bin:$PATH
COPY run.py /opt/elt/run_harness.py
RUN mcode --version
