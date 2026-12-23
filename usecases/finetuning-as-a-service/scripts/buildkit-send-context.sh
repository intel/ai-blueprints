#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# buildkit-send-context.sh <namespace> <job> <context-dir>
#
# Streams an image's build context into its BuildKit Job. The Job's pod starts
# with an empty /workspace and waits for /workspace/.ready (see the
# buildkit-job.yaml files), so the build works from any machine with kubectl,
# whichever node the pod lands on: no hostPath, nothing shared with the node.
set -euo pipefail

ns="${1:?namespace}"; job="${2:?job name}"; dir="${3:?context directory}"
[[ -d "${dir}" ]] || { echo "ERROR: build context ${dir} not found" >&2; exit 1; }

pod=""
for _ in $(seq 1 150); do
  pod="$(kubectl get pods -n "${ns}" -l job-name="${job}" -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)"
  if [[ -n "${pod}" ]] \
     && [[ "$(kubectl get pod "${pod}" -n "${ns}" -o jsonpath='{.status.phase}' 2>/dev/null)" == "Running" ]]; then
    break
  fi
  pod=""
  sleep 2
done
[[ -n "${pod}" ]] || { echo "ERROR: the build pod of job ${job} did not start in 300 s" >&2; exit 1; }

echo "Sending the build context ${dir} to ${ns}/${pod}"
# Dependencies and caches are rebuilt inside the image, so they are not sent.
tar -C "${dir}" --exclude=node_modules --exclude=.next --exclude=.venv \
    --exclude=__pycache__ --exclude=.git -cf - . \
  | kubectl exec -i -n "${ns}" "${pod}" -c buildkit -- tar -xof - -C /workspace
kubectl exec -n "${ns}" "${pod}" -c buildkit -- touch /workspace/.ready
