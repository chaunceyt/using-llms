package controller

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/workqueue"
)

// recordingProvisioner records the namespaces it was asked to provision.
type recordingProvisioner struct {
	mu       sync.Mutex
	seen     map[string]int
	failures map[string]int
}

func (r *recordingProvisioner) Ensure(_ context.Context, namespace string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.seen[namespace]++
	if r.failures[namespace] > 0 {
		r.failures[namespace]--
		return errors.New("provisioning failed")
	}
	return nil
}

func (r *recordingProvisioner) count(namespace string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.seen[namespace]
}

func testLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

func TestRunProvisionsNamespaces(t *testing.T) {
	client := fake.NewSimpleClientset(
		namespace("production"),
		namespace("staging"),
		namespace("kube-system"),
	)
	prov := &recordingProvisioner{seen: map[string]int{}}
	ctrl := New(client, prov, testLogger(), Options{
		Workers:           1,
		ExcludeNamespaces: []string{"kube-system"},
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- ctrl.Run(ctx) }()

	waitFor(t, func() bool {
		return prov.count("production") == 1 && prov.count("staging") == 1
	})

	cancel()
	if err := <-done; err != nil {
		t.Fatalf("Run: %v", err)
	}
	if got := prov.count("kube-system"); got != 0 {
		t.Errorf("excluded namespace kube-system provisioned %d times, want 0", got)
	}
}

func TestRunRetriesFailedNamespaces(t *testing.T) {
	client := fake.NewSimpleClientset(namespace("flaky"))
	prov := &recordingProvisioner{
		seen:     map[string]int{},
		failures: map[string]int{"flaky": 1},
	}
	ctrl := New(client, prov, testLogger(), Options{Workers: 1})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- ctrl.Run(ctx) }()

	// The first attempt fails; the workqueue must requeue with backoff and
	// the retry must succeed.
	waitFor(t, func() bool { return prov.count("flaky") >= 2 })

	cancel()
	if err := <-done; err != nil {
		t.Fatalf("Run: %v", err)
	}
}

func TestEnqueueSkipsTerminatingAndExcludedNamespaces(t *testing.T) {
	ctrl := New(nil, nil, testLogger(), Options{ExcludeNamespaces: []string{"kube-system"}})
	queue := workqueue.NewRateLimitingQueue(workqueue.DefaultControllerRateLimiter())
	defer queue.ShutDown()

	ctrl.enqueue(queue, namespace("production"))
	ctrl.enqueue(queue, namespace("kube-system"))
	ctrl.enqueue(queue, &corev1.Namespace{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "dying",
			DeletionTimestamp: &metav1.Time{Time: time.Now()},
		},
	})

	if queue.Len() != 1 {
		t.Fatalf("queue length = %d, want 1", queue.Len())
	}
	item, shutdown := queue.Get()
	if shutdown {
		t.Fatal("queue shut down unexpectedly")
	}
	defer queue.Done(item)
	if item.(string) != "production" {
		t.Errorf("queued namespace = %v, want production", item)
	}
}

func TestNamespaceFromHandlesTombstones(t *testing.T) {
	ns := namespace("production")
	got, ok := namespaceFrom(cache.DeletedFinalStateUnknown{Key: "production", Obj: ns})
	if !ok || got != ns {
		t.Errorf("namespaceFrom(tombstone) = %v, %v; want the namespace and true", got, ok)
	}
	if _, ok := namespaceFrom("not a namespace"); ok {
		t.Error("namespaceFrom(random object) = true, want false")
	}
}

func namespace(name string) *corev1.Namespace {
	return &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: name}}
}

func waitFor(t *testing.T, condition func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if condition() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("condition not met within 10s")
}
