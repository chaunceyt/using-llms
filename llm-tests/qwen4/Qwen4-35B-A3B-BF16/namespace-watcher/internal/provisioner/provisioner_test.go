package provisioner

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"strings"
	"testing"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"

	"namespace-watcher/internal/resources"
)

// fakeCluster is an in-memory stand-in for the API server, shared by all
// per-GVR fake resource clients.
type fakeCluster struct {
	store     map[string]*unstructured.Unstructured // key: resource/namespace/name
	creates   int
	updates   int
	createErr error
	getErr    error
	updateErr error
}

type fakeResourceClient struct {
	cluster   *fakeCluster
	gvr       schema.GroupVersionResource
	namespace string
}

func (c *fakeResourceClient) key(name string) string {
	return c.gvr.Resource + "/" + c.namespace + "/" + name
}

func (c *fakeResourceClient) Create(_ context.Context, obj *unstructured.Unstructured, _ metav1.CreateOptions, _ ...string) (*unstructured.Unstructured, error) {
	if c.cluster.createErr != nil {
		return nil, c.cluster.createErr
	}
	key := c.key(obj.GetName())
	if _, exists := c.cluster.store[key]; exists {
		return nil, apierrors.NewAlreadyExists(schema.GroupResource{Resource: c.gvr.Resource}, obj.GetName())
	}
	c.cluster.creates++
	stored := obj.DeepCopy()
	c.cluster.store[key] = stored
	return stored, nil
}

func (c *fakeResourceClient) Get(_ context.Context, name string, _ metav1.GetOptions, _ ...string) (*unstructured.Unstructured, error) {
	if c.cluster.getErr != nil {
		return nil, c.cluster.getErr
	}
	obj, exists := c.cluster.store[c.key(name)]
	if !exists {
		return nil, apierrors.NewNotFound(schema.GroupResource{Resource: c.gvr.Resource}, name)
	}
	return obj.DeepCopy(), nil
}

func (c *fakeResourceClient) Update(_ context.Context, obj *unstructured.Unstructured, _ metav1.UpdateOptions, _ ...string) (*unstructured.Unstructured, error) {
	if c.cluster.updateErr != nil {
		return nil, c.cluster.updateErr
	}
	c.cluster.updates++
	stored := obj.DeepCopy()
	c.cluster.store[c.key(obj.GetName())] = stored
	return stored, nil
}

func newTestProvisioner(cluster *fakeCluster) *Provisioner {
	return &Provisioner{
		clientFor: func(gvr schema.GroupVersionResource, namespace string) resourceClient {
			return &fakeResourceClient{cluster: cluster, gvr: gvr, namespace: namespace}
		},
		logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
}

func TestEnsureCreatesAllResources(t *testing.T) {
	cluster := &fakeCluster{store: map[string]*unstructured.Unstructured{}}
	p := newTestProvisioner(cluster)

	if err := p.Ensure(context.Background(), "production"); err != nil {
		t.Fatalf("Ensure: %v", err)
	}
	if cluster.creates != 6 {
		t.Errorf("creates = %d, want 6", cluster.creates)
	}
	if len(cluster.store) != 6 {
		t.Errorf("store has %d objects, want 6", len(cluster.store))
	}

	quota, ok := cluster.store["resourcequotas/production/production-quota"]
	if !ok {
		t.Fatalf("ResourceQuota not stored; store keys: %v", storeKeys(cluster.store))
	}
	hard, _, err := unstructured.NestedStringMap(quota.Object, "spec", "hard")
	if err != nil || hard["pods"] != "100" {
		t.Errorf("stored quota hard.pods = %q (err=%v), want 100", hard["pods"], err)
	}
}

func TestEnsureIsIdempotent(t *testing.T) {
	cluster := &fakeCluster{store: map[string]*unstructured.Unstructured{}}
	p := newTestProvisioner(cluster)

	if err := p.Ensure(context.Background(), "production"); err != nil {
		t.Fatalf("first Ensure: %v", err)
	}
	if err := p.Ensure(context.Background(), "production"); err != nil {
		t.Fatalf("second Ensure: %v", err)
	}
	if cluster.updates != 0 {
		t.Errorf("updates = %d, want 0 on unchanged resources", cluster.updates)
	}
	if len(cluster.store) != 6 {
		t.Errorf("store has %d objects, want 6", len(cluster.store))
	}
}

func TestEnsureUpdatesDriftedResource(t *testing.T) {
	cluster := &fakeCluster{store: map[string]*unstructured.Unstructured{}}

	// Seed a drifted LimitRange: memory default of 1Gi instead of 256Mi.
	drifted := seed(t, cluster, findKind(t, resources.ForNamespace("production"), "LimitRange"))
	setPath(t, drifted.Object, "1Gi", "spec", "limits", 0, "default", "memory")
	drifted.SetResourceVersion("42")

	p := newTestProvisioner(cluster)
	if err := p.Ensure(context.Background(), "production"); err != nil {
		t.Fatalf("Ensure: %v", err)
	}

	if cluster.updates != 1 {
		t.Errorf("updates = %d, want 1", cluster.updates)
	}
	stored := cluster.store[storeKey("limitranges", drifted)]
	got := at(t, stored.Object, "spec", "limits", 0, "default", "memory")
	if got != "256Mi" {
		t.Errorf("stored limitrange memory = %v, want 256Mi", got)
	}
	// The update must carry the existing resourceVersion for optimistic
	// concurrency.
	if stored.GetResourceVersion() != "42" {
		t.Errorf("stored resourceVersion = %q, want 42", stored.GetResourceVersion())
	}
}

func TestEnsureTreatsEquivalentNumbersAsEqual(t *testing.T) {
	cluster := &fakeCluster{store: map[string]*unstructured.Unstructured{}}

	// Seed the NetworkPolicy with the port as a float64, the way an API
	// server response may decode it; this must not trigger an update.
	policy := seed(t, cluster, findKind(t, resources.ForNamespace("production"), "NetworkPolicy"))
	setPath(t, policy.Object, float64(3000), "spec", "ingress", 0, "ports", 0, "port")

	p := newTestProvisioner(cluster)
	if err := p.Ensure(context.Background(), "production"); err != nil {
		t.Fatalf("Ensure: %v", err)
	}
	if cluster.updates != 0 {
		t.Errorf("updates = %d, want 0 for numerically equivalent content", cluster.updates)
	}
}

func TestEnsurePropagatesCreateError(t *testing.T) {
	cluster := &fakeCluster{store: map[string]*unstructured.Unstructured{}, createErr: errors.New("boom")}
	p := newTestProvisioner(cluster)

	err := p.Ensure(context.Background(), "production")
	if err == nil {
		t.Fatal("Ensure: want error, got nil")
	}
	if !strings.Contains(err.Error(), "LimitRange") {
		t.Errorf("error %q should mention the failing kind", err)
	}
}

func TestEnsurePropagatesGetError(t *testing.T) {
	cluster := &fakeCluster{store: map[string]*unstructured.Unstructured{}, getErr: errors.New("boom")}

	// Pre-seed the LimitRange so its Create hits AlreadyExists and the
	// subsequent Get fails.
	seed(t, cluster, findKind(t, resources.ForNamespace("production"), "LimitRange"))

	p := newTestProvisioner(cluster)
	if err := p.Ensure(context.Background(), "production"); err == nil {
		t.Fatal("Ensure: want error, got nil")
	}
}

func storeKey(resource string, obj *unstructured.Unstructured) string {
	return resource + "/" + obj.GetNamespace() + "/" + obj.GetName()
}

// seed stores a deep copy of obj in the cluster and returns the stored copy
// so the test can drift it.
func seed(t *testing.T, cluster *fakeCluster, obj resources.Object) *unstructured.Unstructured {
	t.Helper()
	stored := obj.Obj.DeepCopy()
	cluster.store[storeKey(obj.GVR.Resource, stored)] = stored
	return stored
}

func storeKeys(store map[string]*unstructured.Unstructured) []string {
	out := make([]string, 0, len(store))
	for k := range store {
		out = append(out, k)
	}
	return out
}

func findKind(t *testing.T, objs []resources.Object, kind string) resources.Object {
	t.Helper()
	for _, obj := range objs {
		if obj.Obj.GetKind() == kind {
			return obj
		}
	}
	t.Fatalf("no %s in objects", kind)
	return resources.Object{}
}

// at walks obj through path, where string segments index maps and int
// segments index lists.
func at(t *testing.T, obj map[string]any, path ...any) any {
	t.Helper()
	var current any = obj
	for _, segment := range path {
		switch node := current.(type) {
		case map[string]any:
			current = node[segment.(string)]
		case []any:
			current = node[segment.(int)]
		default:
			t.Fatalf("at %v: %T has no child at %v", path, current, segment)
		}
	}
	return current
}

// setPath sets obj at path to value, walking maps by string keys and lists
// by int indices.
func setPath(t *testing.T, obj map[string]any, value any, path ...any) {
	t.Helper()
	if len(path) == 0 {
		t.Fatal("setPath: empty path")
	}
	parent := at(t, obj, path[:len(path)-1]...)
	leaf := path[len(path)-1]
	switch node := parent.(type) {
	case map[string]any:
		node[leaf.(string)] = value
	case []any:
		node[leaf.(int)] = value
	default:
		t.Fatalf("setPath: cannot set into %T", parent)
	}
}
