#!/bin/bash
# Download the pinned Linux/amd64 provisioning tools into this checkout only.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p .state/bin .state/tmp
test "$(uname -sm)" = 'Linux x86_64'
cd .state/tmp
curl -fsSL --retry 3 --max-time 150 https://kind.sigs.k8s.io/dl/v0.27.0/kind-linux-amd64 -o kind
echo 'a6875aaea358acf0ac07786b1a6755d08fd640f4c79b7a2e46681cc13f49a04b  kind' | sha256sum -c -
install -m 700 kind ../bin/kind
curl -fsSL --retry 3 --max-time 150 https://get.helm.sh/helm-v3.17.3-linux-amd64.tar.gz -o helm.tar.gz
echo 'ee88b3c851ae6466a3de507f7be73fe94d54cbf2987cbaa3d1a3832ea331f2cd  helm.tar.gz' | sha256sum -c -
tar -xzf helm.tar.gz linux-amd64/helm
install -m 700 linux-amd64/helm ../bin/helm
