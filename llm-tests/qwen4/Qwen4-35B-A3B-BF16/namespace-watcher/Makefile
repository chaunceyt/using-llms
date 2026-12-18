BINARY := namespace-watcher
IMAGE  := namespace-watcher:latest
PKG    := ./cmd/namespace-watcher

.PHONY: all build test vet fmt clean docker run

all: fmt vet test build

build:
	go build -o bin/$(BINARY) $(PKG)

test:
	go test ./...

vet:
	go vet ./...

fmt:
	gofmt -w .

clean:
	rm -rf bin

docker:
	docker build -t $(IMAGE) .

run: build
	./bin/$(BINARY)