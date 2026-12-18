# namespace-watcher

A Kubernetes controller that watches for namespace creation and initializes
each new namespace with a default resource set. Every object is built and
applied with the `unstructured` package through the dynamic client, so the
watcher needs no typed dependencies for the resources it manages.

## What gets provisioned

For every namespace that is created (or re-reconciled), the following
resources are applied:

| Resource | Name | Purpose |
|---|---|---|
| `LimitRange` | `default-limits` | Container defaults: 256Mi/500m, requests 128Mi/100m, max 2Gi/2 |
| `ResourceQuota` | `<namespace>-quota` | Namespace-wide quotas (cpu/memory requests & limits, pods, services, PVCs) |
| `ServiceAccount` | `myapp-sa` | Identity for workloads in the namespace |
| `Role` | `myapp-role` | Read-only (`get`, `list`) access to configmaps |
| `RoleBinding` | `myapp-rolebinding` | Binds the role to the service account |
| `NetworkPolicy` | `myapp-network-policy` | Ingress from `app=nginx-ingress` on TCP 3000; egress to `app=postgres` on TCP 5432 and DNS (UDP 53) to any namespace |

The default values live in [`internal/resources`](internal/resources/resources.go)
as plain Go literals that mirror the manifests one-to-one.

## Architecture

```
namespace informer ──> rate-limited workqueue ──> workers ──> provisioner ──> dynamic client
      (watch)              (dedupe + retry)                  (ensure)         (unstructured)
```

- **`internal/resources`** — pure builders: each default object as an
  `*unstructured.Unstructured` plus the GVR needed to address it. No client,
  no side effects, fully unit-testable.
- **`internal/provisioner`** — the *ensure* logic. For each object it
  creates it, or — if it already exists — updates it only when its content
  differs from the defaults. Content comparison ignores server-managed
  fields (`metadata`, `status`) and canonicalizes numbers through JSON, so
  numerically equivalent representations never cause churn.
- **`internal/controller`** — a shared index informer on namespaces feeds a
  rate-limited workqueue; workers drain the queue and call the provisioner.
  Failures are requeued with exponential backoff; a namespace that disappears
  mid-flight is dropped (Kubernetes garbage collects its resources).
- **`cmd/namespace-watcher`** — wiring: flags, kubeconfig resolution,
  signal handling, graceful shutdown.

## Behavior

- **Idempotent.** Applying the same defaults twice is a no-op; existing
  resources are only updated when they drift from the defaults.
- **Converging.** Because of the ensure semantics, changing the default
  values and restarting (or waiting for the resync period) re-asserts the
  new values across all namespaces. Manual edits to these resources are
  reverted on the next reconcile — the watcher owns them.
- **Restart-safe.** The informer delivers existing namespaces at startup, so
  a watcher restart re-asserts the defaults cluster-wide.
- **System namespaces excluded by default** (`kube-system`, `kube-public`,
  `kube-node-lease`) — a LimitRange in `kube-system` would silently change
  the limits of system pods. Override with `--exclude-namespaces`.
- **Deletion.** When a namespace is deleted, Kubernetes garbage collects all
  of its namespaced resources; the watcher only logs the event.
- **Single replica.** Run one replica; concurrent reconcilers are safe but
  issue redundant writes. Add leader election if you need HA.

> **Warning:** the NetworkPolicy selects pods labeled `app: myapp`. If such
> pods exist in a provisioned namespace, their ingress/egress is restricted
> to the rules above immediately.

## Quick start

### Local (uses `~/.kube/config` or `KUBECONFIG`)

```sh
make run
# or explicitly:
go run ./cmd/namespace-watcher -kubeconfig ~/.kube/config -v
```

### In a cluster

```sh
docker build -t namespace-watcher:latest .
# push the image to your registry and update deploy/deployment.yaml

kubectl apply -f deploy/rbac.yaml
kubectl apply -f deploy/deployment.yaml
```

### Verify

```sh
kubectl create namespace demo
kubectl -n demo get limitrange,resourcequota,sa,role,rolebinding,networkpolicy
```

## Configuration

| Flag | Default | Description |
|---|---|---|
| `-kubeconfig` | *(auto)* | Kubeconfig path. When empty: in-cluster config first, then `~/.kube/config`. |
| `-resync-period` | `1h` | How often all namespaces are re-reconciled so changed defaults converge. `0` disables. |
| `-workers` | `2` | Number of concurrent namespace reconcilers. |
| `-exclude-namespaces` | `kube-system,kube-public,kube-node-lease` | Comma-separated namespaces to skip. `""` provisions every namespace. |
| `-v` | `false` | Debug logging. |

## Changing the defaults

Edit the builders in [`internal/resources/resources.go`](internal/resources/resources.go)
(names and values are constants/literals at the top of each builder), redeploy,
and every namespace converges on the next reconcile (startup or resync).
Unit tests in the same package pin the current values — update them together.

## Development

```sh
make all   # fmt, vet, test, build
make test  # go test ./...
```

Tests cover the resource builders (values and wiring), the provisioner
(create / idempotent / drift-update / error propagation, against an in-memory
fake), and the controller (watch → queue → provision flow with a fake
clientset, retry on failure, exclusions).