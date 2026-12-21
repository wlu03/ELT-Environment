#!/bin/bash
set -euo pipefail
study=.state/study/ELT-taskgen
tag=local/elt-pilot-file:0.6.0-ca-temporal1
docker pull airbyte/source-file:0.6.0
base=$(docker inspect airbyte/source-file:0.6.0 --format '{{index .RepoDigests 0}}')
user=$(docker inspect airbyte/source-file:0.6.0 --format '{{.Config.User}}')
echo "Public base $base, user $user"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/ca.crt" "$tmp/temporal.py" "$tmp/Dockerfile"; rmdir "$tmp"' EXIT
cp "$study/source_tls/ca.crt" "$study/runtime-images/source-file/temporal.py" "$tmp/"
chmod 644 "$tmp/temporal.py" "$tmp/ca.crt"
{
echo "FROM $base"
cat <<'EOF'
USER root
COPY ca.crt /usr/local/share/ca-certificates/elt-study.crt
RUN update-ca-certificates && python - <<'PY'
import certifi,pathlib
ca=pathlib.Path("/usr/local/share/ca-certificates/elt-study.crt").read_bytes()
bundle=pathlib.Path(certifi.where())
if ca.strip() not in bundle.read_bytes():
    with bundle.open("ab") as f: f.write(b"\n"+ca+b"\n")
PY
EOF
tail -n+2 "$study/runtime-images/source-file/Dockerfile"
if [[ -n "$user" ]];then echo "USER $user";fi
} >"$tmp/Dockerfile"
docker build -t "$tag" "$tmp"
docker run --rm --network none --entrypoint python "$tag" -c 'import certifi;from source_file.temporal import normalize_record; import datetime; print(normalize_record({"date":datetime.date(2025,1,1)})); assert open("/usr/local/share/ca-certificates/elt-study.crt","rb").read().strip() in open(certifi.where(),"rb").read()'
docker save "$tag" | docker exec -i airbyte-abctl-control-plane ctr -n k8s.io images import -
