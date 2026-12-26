#!/bin/sh
# Runs the one-line installer inside a clean distribution image and checks the outcome.
# Used by .github/workflows/verify-release.yml; needs docker.
#
#   usage: verify-in-container.sh IMAGE EXPECT [SETUP]
#
# IMAGE   a container image that has curl or wget (BusyBox wget is enough)
# EXPECT  gnu     the glibc build must be installed and pass the smoke test
#         musl    the static musl build must be installed and pass the smoke test
#         refuse  the installer must stop with a message that names the C library
#                 and install nothing
# SETUP   optional shell command run in the container first (to install tar, ...)
#
# Environment:
#   INSTALLER_URL    where install.sh is fetched from (required); /repo/install.sh is
#                    the one of this checkout (the repository is mounted at /repo)
#   FFFMPEG_VERSION  release to install (default: the latest)
#   FFFMPEG_BASE_URL passed through to install.sh when set
#   DOCKER_ARGS      extra arguments for docker run (e.g. --network host)
set -eu

[ $# -ge 2 ] || { echo "usage: $0 IMAGE EXPECT [SETUP]" >&2; exit 2; }
IMAGE=$1
EXPECT=$2
SETUP=${3:-}
: "${INSTALLER_URL:?INSTALLER_URL is not set}"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

# shellcheck disable=SC2016  # the script below is expanded inside the container
INNER='
set -eu
if [ -n "$SETUP" ]; then sh -c "$SETUP" >/dev/null; fi
printf "C library: "
getconf GNU_LIBC_VERSION 2>/dev/null || { ls /lib/ld-musl-* 2>/dev/null | head -n 1; } || echo unknown
# --retry: raw.githubusercontent.com answers 503 now and then; this test is about the
# release and the installer, not about that host.
if command -v curl >/dev/null 2>&1; then get="curl -fsSL --retry 5"; else get="wget -qO-"; fi
case "$INSTALLER_URL" in /*) get=cat ;; esac
echo "\$ $get $INSTALLER_URL | sh"
status=0
$get "$INSTALLER_URL" > /tmp/install.sh
# Piped into sh, the way the README says.
sh < /tmp/install.sh > /tmp/install.log 2>&1 || status=$?
cat /tmp/install.log
case "$EXPECT" in
  refuse)
    [ "$status" -ne 0 ] || { echo "FAIL: the installer was expected to refuse this system" >&2; exit 1; }
    grep -Eq "musl|too old" /tmp/install.log || { echo "FAIL: the refusal does not name the C library" >&2; exit 1; }
    [ ! -e "$HOME/.local/bin/fffmpeg" ] || { echo "FAIL: files were installed" >&2; exit 1; }
    echo "refused, as expected"
    ;;
  gnu | musl)
    [ "$status" -eq 0 ] || { echo "FAIL: the installer failed (exit $status)" >&2; exit 1; }
    grep -q "linux-$EXPECT" /tmp/install.log || { echo "FAIL: expected the $EXPECT build" >&2; exit 1; }
    "$HOME/.local/bin/fffmpeg" -version
    sh /repo/packaging/smoke-test.sh "$HOME/.local/bin"
    ;;
  *) echo "unknown EXPECT: $EXPECT" >&2; exit 2 ;;
esac
'

# shellcheck disable=SC2086  # DOCKER_ARGS holds options
exec docker run --rm ${DOCKER_ARGS:-} \
  -v "$ROOT":/repo:ro \
  -e INSTALLER_URL -e FFFMPEG_VERSION="${FFFMPEG_VERSION:-}" ${FFFMPEG_BASE_URL:+-e FFFMPEG_BASE_URL} ${FFFMPEG_LIBC:+-e FFFMPEG_LIBC} \
  -e EXPECT="$EXPECT" -e SETUP="$SETUP" \
  -e EXPECT_ENCODERS="libopenh264 librav1e" -e REJECT_ENCODERS="libsvtav1 libx264 h264_videotoolbox" \
  "$IMAGE" sh -c "$INNER"
