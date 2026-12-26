# Container image of FFFmpeg: the static (musl) release binaries and nothing else.
# No shell, no package manager, no C library.
#
#   docker run --rm -v "$PWD":/work ghcr.io/dogukanerguner/fffmpeg -i in.mp4 out.webm
#   docker run --rm -v "$PWD":/work --entrypoint fffprobe ghcr.io/dogukanerguner/fffmpeg in.mp4
#
# Built by .github/workflows/release.yml from the release archives; the build context
# (prepared by packaging/docker/context.sh) holds
#   amd64/fffmpeg, amd64/fffprobe, arm64/fffmpeg, arm64/fffprobe, licenses/, tmp/ (empty)
FROM scratch
ARG TARGETARCH
COPY --chmod=0755 ${TARGETARCH}/fffmpeg ${TARGETARCH}/fffprobe /usr/local/bin/
COPY licenses/ /usr/share/doc/fffmpeg/
COPY --chmod=1777 tmp/ /tmp/
ENV PATH=/usr/local/bin
WORKDIR /work
ENTRYPOINT ["fffmpeg"]
