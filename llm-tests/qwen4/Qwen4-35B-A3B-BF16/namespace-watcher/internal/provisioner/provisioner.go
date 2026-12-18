// Package provisioner creates and updates the default resources in a
// namespace through the dynamic client, using unstructured objects.
package provisioner

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"maps"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/dynamic"

	"namespace-watcher/internal/resources"
)

// resourceClient is the subset of dynamic.ResourceInterface used here; it
// keeps the provisioner testable without a fake dynamic client.
type resourceClient interface {
	Create(ctx context.Context, obj *unstructured.Unstructured, options metav1.CreateOptions, subresources ...string) (*unstructured.Unstructured, error)
	Get(ctx context.Context, name string, options metav1.GetOptions, subresources ...string) (*unstructured.Unstructured, error)
	Update(ctx context.Context, obj *unstructured.Unstructured, options metav1.UpdateOptions, subresources ...string) (*unstructured.Unstructured, error)
}

// Provisioner applies the default resource set to namespaces.
type Provisioner struct {
	clientFor func(gvr schema.GroupVersionResource, namespace string) resourceClient
	logger    *slog.Logger
}

func New(dyn dynamic.Interface, logger *slog.Logger) *Provisioner {
	return &Provisioner{
		clientFor: func(gvr schema.GroupVersionResource, namespace string) resourceClient {
			return dyn.Resource(gvr).Namespace(namespace)
		},
		logger: logger,
	}
}

// Ensure makes sure every default resource exists in the namespace with the
// current default values. It is safe to call repeatedly: existing resources
// are only updated when their content differs from the defaults, so changed
// default values converge on the next reconcile.
func (p *Provisioner) Ensure(ctx context.Context, namespace string) error {
	for _, res := range resources.ForNamespace(namespace) {
		client := p.clientFor(res.GVR, res.Obj.GetNamespace())
		if err := p.ensure(ctx, client, res.Obj); err != nil {
			return fmt.Errorf("%s %q: %w", res.Obj.GetKind(), res.Obj.GetName(), err)
		}
	}
	return nil
}

func (p *Provisioner) ensure(ctx context.Context, client resourceClient, desired *unstructured.Unstructured) error {
	_, err := client.Create(ctx, desired, metav1.CreateOptions{})
	switch {
	case err == nil:
		p.logger.Info("created default resource",
			"kind", desired.GetKind(), "namespace", desired.GetNamespace(), "name", desired.GetName())
		return nil
	case apierrors.IsAlreadyExists(err):
		return p.updateIfChanged(ctx, client, desired)
	default:
		return err
	}
}

func (p *Provisioner) updateIfChanged(ctx context.Context, client resourceClient, desired *unstructured.Unstructured) error {
	existing, err := client.Get(ctx, desired.GetName(), metav1.GetOptions{})
	if err != nil {
		return err
	}
	if sameContent(existing.Object, desired.Object) {
		p.logger.Debug("default resource up to date",
			"kind", desired.GetKind(), "namespace", desired.GetNamespace(), "name", desired.GetName())
		return nil
	}

	// The update replaces the object, so carry the server-assigned
	// resourceVersion for optimistic concurrency.
	desired.SetResourceVersion(existing.GetResourceVersion())
	if _, err := client.Update(ctx, desired, metav1.UpdateOptions{}); err != nil {
		return err
	}
	p.logger.Info("updated default resource",
		"kind", desired.GetKind(), "namespace", desired.GetNamespace(), "name", desired.GetName())
	return nil
}

// sameContent reports whether two objects carry the same desired state.
// metadata (resourceVersion, managedFields, ...) and status are server-managed
// and ignored. Content is canonicalized through JSON so equivalent values in
// different numeric representations (int64 vs float64 vs json.Number) compare
// equal.
func sameContent(a, b map[string]any) bool {
	ja, err := json.Marshal(content(a))
	if err != nil {
		return false
	}
	jb, err := json.Marshal(content(b))
	if err != nil {
		return false
	}
	return string(ja) == string(jb)
}

func content(obj map[string]any) map[string]any {
	c := maps.Clone(obj)
	delete(c, "metadata")
	delete(c, "status")
	return c
}
