FROM elt-swe-claude:latest AS claude
FROM elt-swe-duckdb:latest

COPY --from=claude /usr/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe /usr/local/bin/claude
COPY openhands/elt-swe-openhands/model_relay.py /opt/elt/model_relay.py
RUN claude --version
