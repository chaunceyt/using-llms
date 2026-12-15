# OpenShell

A safe, private runtime for AI agents. Providing sandboxed environments from Nvidia.

"Out of process enforcement"

### Core components
Gateway - control-plane API reconciles the sandbox lifecycle
Sandbox - the isolated runtime with policy-enforced egress routing
Policy Engine - enforce constraints at filesystem, network, and process layers

### Enforcement
Filesystem - prevents reads/writes outside allowed paths
Network - blocks outbound connections
Processs - blocks privolege escaltion and "dangerous" syscalls

## Usage

Switched to using openshell by default for local agent development / usage. It is safer...

Primary harness/agent I use is `claude code`. I sometimes use `codex` and have used a number of other similar tools. 

### Create Profiles

* [git.yaml](git.yaml)
* [godev.yaml](godev.yaml)
* [local-llama-cpp.yaml](local-llama-cpp.yaml)

```bash
# lint
openshell profile lint -f local-llama-cpp.yaml 
openshell profile lint -f git.yaml 
openshell profile lint -f godev.yaml

# create
openshell profile import -f local-llama-cpp.yaml
openshell profile import -f git.yaml
openshell profile import -f godev.yaml
```

### Create providers

```bash
export ANTHROPIC_AUTH_TOKEN="your-api-key-here"
openshell provider create --name=llm-local --type=llm-work  --credential ANTHROPIC_AUTH_TOKEN=$ANTHROPIC_AUTH_TOKEN
openshell provider create --name=github --type=github
openshell propvider create --name=go-dev --type=go-dev
```


### Creating a policy

```yaml
version: 1

filesystem_policy:
  include_workdir: true
  read_only:
    - /usr
    - /lib
    - /proc
    - /dev/urandom
    - /app
    - /etc
    - /var/log
  read_write:
    - /sandbox
    - /tmp
    - /dev/null

process:
  run_as_user: sandbox
  run_as_group: sandbox

```

### Creating a sandbox

```bash
openshell sandbox create \
    --name llm-work \
    --policy policy.yaml \
    --from chaunceyt/openshell-demo:v2 \
    --provider llm-local \
    --provider github \
    --provider go-dev \
    --auto-providers -v \
    --upload setup-sandbox.sh:/sandbox/setup-sandbox.sh \
    --detach
```

### Updating Policy
There are time when the need to update the policy without recreating the sandbox.

```bash
openshell policy update \
  --add-endpoint sum.golang.org:443 \
  --binary /sandbox/go/bin/go \
  --wait
```
### Get Policy

```bash
openshell policy get --full <name>
```

### Connect
```bash
openshell sandbox exec <sandbox-name> --tty -- bash
```

### Monitor logs

```bash
openshell logs <sandbox-name> --tail
```

### transfer files

```bash
# upload
openshell sandbox upload <sandbox-name> /path/to/file|dir /sandbox/<target>

# download
openshell sandbox download <sandbox-name> /sandbox/path/to/file|dir
```

### custom sandbox container

- https://github.com/NVIDIA/OpenShell-Community/tree/main/sandboxes

example: Add go to the environment

```
FROM ghcr.io/nvidia/openshell-community/sandboxes/base

# Install Golang
RUN apt-get update && apt-get install -y <package>

# Setup working directory for the sandbox user
WORKDIR /sandbox
USER 998
```
Build container to be used by openshell

```bash
docker build -t openshell-golang-go:v1 .

openshell sandbox create --name <sandbox-name> \
    --from golang-go:v1 \
    --upload ./setup-sandbox.sh:/sandbox/ \
    --policy ./policy.yaml \
    --no-auto-providers  \
    --env ANTHROPIC_AUTH_TOKEN=llama \
    --env ANTHROPIC_BASE_URL=http://192.168.4.24:8889
```

Build sandbox from a Dockerfile

```bash
openshell sandbox create \
    --name "pi" \
    --from "./Dockerfile" \
    --policy "./policy.yaml"
```

### TUI Monitor

Tool that allows to monitor state of one to many sandboxes. Review submitted rules to allow/reject endpoints an agent requests access to.

```bash
openshell term
```

# Sources
- https://github.com/NVIDIA/OpenShell
- https://github.com/NVIDIA/OpenShell-Community
- https://docs.nvidia.com/openshell/sandboxes/policies
- https://docs.nvidia.com/openshell/sandboxes/manage-sandboxes




