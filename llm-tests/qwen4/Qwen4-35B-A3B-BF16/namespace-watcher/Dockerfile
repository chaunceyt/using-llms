FROM golang:1.27 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /namespace-watcher ./cmd/namespace-watcher

FROM gcr.io/distroless/static:nonroot
COPY --from=build /namespace-watcher /namespace-watcher
USER 65532:65532
ENTRYPOINT ["/namespace-watcher"]