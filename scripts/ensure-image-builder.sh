#!/usr/bin/env bash
# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
# ensure-image-builder.sh <Dockerfile> [<Dockerfile> ...]
#
# Makes a container image builder available for the use-case deploy.sh scripts
# so the operator doesn't set one up by hand. On containerd (docker absent) it
# installs buildkit if missing, starts buildkitd (containerd worker, k8s.io
# namespace), and pre-stages each Dockerfile's base image via the containerd
# daemon (proxy-aware) so builds also work behind a proxy.
#
# buildkitd gets the runc binary that containerd's own config uses (BinaryName),
# so RUN steps work on clusters where runc is not on containerd's PATH (e.g.
# Kubespray's /usr/local/bin/runc). It is written to BUILDKITD_CONFIG.
#
# Env: BUILDKIT_VERSION, SKIP_BUILDER_BOOTSTRAP=true, CONTAINER_TOOL,
#      RUNC_PATH (override the detected runc), BUILDKITD_CONFIG
#      (default /etc/buildkit/ai-blueprints.toml), http(s)_proxy / no_proxy.
# =============================================================================
set -euo pipefail

BUILDKIT_VERSION="${BUILDKIT_VERSION:-v0.17.2}"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo -e "${CYAN}[builder]${NC} $*"; }
success() { echo -e "${GREEN}[builder]${NC} $*"; }
warn()    { echo -e "${YELLOW}[builder]${NC} $*"; }
die()     { echo -e "${RED}[builder]${NC} $*" >&2; exit 1; }

[[ "${SKIP_BUILDER_BOOTSTRAP:-false}" == "true" ]] && { info "SKIP_BUILDER_BOOTSTRAP=true — skipping."; exit 0; }

# docker path — caller builds with docker; buildkit not needed here.
if [[ "${CONTAINER_TOOL:-}" == "docker" ]] || { [[ -z "${CONTAINER_TOOL:-}" ]] && ! command -v nerdctl &>/dev/null && command -v docker &>/dev/null; }; then
  info "docker is available — skipping buildkit bootstrap."; exit 0
fi

command -v nerdctl &>/dev/null || die "Neither nerdctl nor docker found. Install one, or set SKIP_BUILD=true with prebuilt images."

SUDO=""; [[ "$(id -u)" -ne 0 ]] && SUDO="sudo"
HP="${http_proxy:-${HTTP_PROXY:-}}"; HPS="${https_proxy:-${HTTPS_PROXY:-}}"; NP="${no_proxy:-${NO_PROXY:-localhost,127.0.0.1}}"

# Install buildkit if missing.
if ! command -v buildkitd &>/dev/null && [[ ! -x /usr/local/bin/buildkitd ]]; then
  info "Installing buildkit ${BUILDKIT_VERSION}..."
  case "$(uname -m)" in
    x86_64|amd64) bk_arch="amd64" ;;
    aarch64|arm64) bk_arch="arm64" ;;
    *) die "Unsupported architecture '$(uname -m)'. Install buildkit manually." ;;
  esac
  tmp="$(mktemp -d)"
  curl -fsSL --retry 3 -o "${tmp}/bk.tar.gz" \
    "https://github.com/moby/buildkit/releases/download/${BUILDKIT_VERSION}/buildkit-${BUILDKIT_VERSION}.linux-${bk_arch}.tar.gz" \
    || { rm -rf "${tmp}"; die "buildkit download failed (check network/proxy)."; }
  ${SUDO} tar -C /usr/local -xzf "${tmp}/bk.tar.gz"; rm -rf "${tmp}"
  success "Installed buildkit to /usr/local/bin."
fi

# The runc binary containerd runs containers with. Kubernetes installers often put
# it off containerd's PATH and set BinaryName in containerd's config instead; the
# buildkit containerd worker asks for plain "runc" unless told otherwise, which
# fails RUN steps with 'exec: "runc": executable file not found in $PATH'.
detect_runc() {
  local path="${RUNC_PATH:-}" f line
  if [[ -z "${path}" ]]; then
    # First BinaryName ending in "runc" (other runtimes, e.g. kata, may be listed too).
    for f in /etc/containerd/config.toml /etc/containerd/conf.d/*.toml; do
      ${SUDO} test -r "$f" 2>/dev/null || continue
      while IFS= read -r line; do
        [[ "${line}" == *runc ]] && { path="${line}"; break; }
      done < <(${SUDO} sed -n 's/^[[:space:]]*BinaryName[[:space:]]*=[[:space:]]*["'"'"']\([^"'"'"']*\)["'"'"'].*/\1/p' "$f")
      [[ -n "${path}" ]] && break
    done
  fi
  # A bare name (e.g. "runc") or nothing in the config: look on the usual paths.
  if [[ -z "${path}" || "${path}" != /* ]]; then
    path=""
    for f in /usr/local/bin/runc /usr/local/sbin/runc /usr/bin/runc /usr/sbin/runc /bin/runc; do
      ${SUDO} test -x "$f" && { path="$f"; break; }
    done
  fi
  [[ -n "${path}" ]] && ${SUDO} test -x "${path}" && echo "${path}"
  return 0
}

BUILDKITD_CONFIG="${BUILDKITD_CONFIG:-/etc/buildkit/ai-blueprints.toml}"
BUILDKITD_ARGS=(--oci-worker=false --containerd-worker=true --containerd-worker-namespace=k8s.io)
RUNC_BIN="$(detect_runc)"
if [[ -n "${RUNC_BIN}" ]]; then
  ${SUDO} mkdir -p "$(dirname "${BUILDKITD_CONFIG}")"
  printf '%s\n' \
    "# Written by ai-blueprints scripts/ensure-image-builder.sh" \
    "[worker.containerd.runtime]" \
    "  name = \"io.containerd.runc.v2\"" \
    "  options = { BinaryName = \"${RUNC_BIN}\" }" \
    | ${SUDO} tee "${BUILDKITD_CONFIG}" >/dev/null
  BUILDKITD_ARGS=(--config "${BUILDKITD_CONFIG}" "${BUILDKITD_ARGS[@]}")
  info "buildkitd will run containers with ${RUNC_BIN}."
else
  warn "No runc binary found (containerd BinaryName or the usual paths). RUN steps may fail"
  warn "with 'runc: executable file not found'; set RUNC_PATH=/path/to/runc and re-run."
fi

start_buildkitd() {
  info "Starting buildkitd..."
  ${SUDO} env HTTP_PROXY="${HP}" HTTPS_PROXY="${HPS}" NO_PROXY="${NP}" \
              http_proxy="${HP}" https_proxy="${HPS}" no_proxy="${NP}" \
    buildkitd "${BUILDKITD_ARGS[@]}" >/tmp/buildkitd.log 2>&1 &
  for _ in $(seq 1 15); do ${SUDO} test -S /run/buildkit/buildkitd.sock && break; sleep 1; done
  ${SUDO} test -S /run/buildkit/buildkitd.sock || die "buildkitd did not start (see /tmp/buildkitd.log)."
  success "buildkitd is up."
}

# Start buildkitd if not running. One this script started earlier without the
# runc config (same worker flags, no --config) is restarted so it picks it up;
# a buildkitd started any other way (e.g. a systemd unit) is left alone.
if pgrep -x buildkitd >/dev/null 2>&1; then
  running="$(pgrep -a -x buildkitd || true)"
  if [[ -n "${RUNC_BIN}" && "${running}" != *"--config ${BUILDKITD_CONFIG}"* ]]; then
    if [[ "${running}" == *"--containerd-worker-namespace=k8s.io"* && "${running}" != *"--config"* ]]; then
      info "Restarting buildkitd (started earlier without the runc config)..."
      ${SUDO} pkill -x buildkitd || true
      for _ in $(seq 1 10); do pgrep -x buildkitd >/dev/null 2>&1 || break; sleep 1; done
      pgrep -x buildkitd >/dev/null 2>&1 && die "buildkitd did not stop; stop it and re-run."
      start_buildkitd
    else
      warn "buildkitd is already running with its own settings, so it may not use ${RUNC_BIN}."
      warn "If RUN steps fail with 'runc: executable file not found', add to its config:"
      warn "  [worker.containerd.runtime] options = { BinaryName = \"${RUNC_BIN}\" }"
    fi
  else
    info "buildkitd already running."
  fi
else
  start_buildkitd
fi

# Pre-stage base images (daemon-side pull honors the proxy; buildkitd's does not).
normalize_ref() {
  local r="$1" first
  if [[ "$r" == *"/"* ]]; then
    first="${r%%/*}"
    [[ "$first" == *.* || "$first" == *:* || "$first" == "localhost" ]] && echo "$r" || echo "docker.io/$r"
  else
    echo "docker.io/library/$r"
  fi
}

declare -A seen=()
for df in "$@"; do
  [[ -f "$df" ]] || { warn "Dockerfile not found: $df"; continue; }
  mapfile -t aliases < <(grep -iE '^[[:space:]]*FROM[[:space:]]' "$df" | sed -nE 's/.*[[:space:]][Aa][Ss][[:space:]]+([A-Za-z0-9_.-]+).*/\1/p')
  while read -r base; do
    [[ -z "$base" || "$base" == "scratch" ]] && continue
    for a in "${aliases[@]:-}"; do [[ "$base" == "$a" ]] && continue 2; done
    ref="$(normalize_ref "$base")"
    [[ -n "${seen[$ref]:-}" ]] && continue
    seen[$ref]=1
    info "Pre-staging base image: ${ref}"
    ${SUDO} env HTTP_PROXY="${HP}" HTTPS_PROXY="${HPS}" NO_PROXY="${NP}" \
                http_proxy="${HP}" https_proxy="${HPS}" no_proxy="${NP}" \
      ctr -n k8s.io content fetch "${ref}" >/dev/null 2>&1 \
      || warn "Could not pre-fetch ${ref} (build will try to pull it directly)."
  done < <(grep -iE '^[[:space:]]*FROM[[:space:]]' "$df" | awk '{print $2}')
done

success "Image builder ready."
