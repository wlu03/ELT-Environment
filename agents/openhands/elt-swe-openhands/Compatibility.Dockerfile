# Keep the original upstream Dockerfile unchanged and pin its historical dependency.
FROM elt-swe-openhands:1.19.1-upstream
COPY constraints-1.19.1.txt /tmp/elt-openhands-legacy.txt
RUN pip install --no-cache-dir -r /tmp/elt-openhands-legacy.txt && pip check
