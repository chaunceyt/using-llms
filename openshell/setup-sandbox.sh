#!/bin/bash

mkdir $HOME/opt
mkdir -p $HOME/workspace/go
mkdir /sandbox/bin

# Setup go
curl -s -LO "https://go.dev/dl/go1.27.5.linux-arm64.tar.gz"
tar -C $HOME/opt -xzf go*.linux-arm64.tar.gz
echo 'export PATH=$PATH:$HOME/opt/go/bin' >> /sandbox/.bashrc
rm  go*.linux-arm64.tar.gz
echo 'export GOROOT="$HOME/opt/go"' >> /sandbox/.bashrc
echo 'export GOPATH="$HOME/workspace/go"' >> /sandbox/.bashrc
echo 'export PATH=$PATH:/sandbox/bin' >> /sandbox/.bashrc
source .bashrc

# Install custom harness
git clone https://github.com/chaunceyt/harness.git
pushd harness
go build -o /sandbox/bin/harness ./cmd/harness
popd

# install llm-eval tool
git clone https://github.com/chaunceyt/llm-eval.git
pushd llm-eval
go build -o /sandbox/bin/llm-eval .
popd




