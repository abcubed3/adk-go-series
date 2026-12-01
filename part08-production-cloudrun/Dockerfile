# Multi-stage distroless build for Part 8 Cloud Run ADK Go service.
# Build from repository root:
#   docker build -f part08-production-cloudrun/Dockerfile -t adk-cloudrun-agent .
FROM golang:1.26 AS builder

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download

COPY internal/ ./internal/
COPY part08-production-cloudrun/ ./part08-production-cloudrun/

RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 \
    go build -trimpath -ldflags="-s -w" -o /out/server ./part08-production-cloudrun

FROM gcr.io/distroless/static-debian12:nonroot

COPY --from=builder /out/server /server

USER nonroot:nonroot
EXPOSE 8080
ENV PORT=8080

ENTRYPOINT ["/server"]
