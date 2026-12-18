// Package controller watches namespaces and provisions the default resource
// set into every one of them.
package controller

import (
	"context"
	"fmt"
	"log/slog"
	"sync"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/workqueue"
)

// Provisioner applies the default resources to a namespace.
type Provisioner interface {
	Ensure(ctx context.Context, namespace string) error
}

// Options configures a Controller.
type Options struct {
	// ResyncPeriod controls how often all namespaces are re-reconciled so
	// that changed default values converge. Zero disables resyncing.
	ResyncPeriod time.Duration
	// Workers is the number of concurrent namespace reconcilers.
	Workers int
	// ExcludeNamespaces are skipped entirely.
	ExcludeNamespaces []string
}

// Controller reconciles namespaces into the default resource set.
type Controller struct {
	client      kubernetes.Interface
	provisioner Provisioner
	opts        Options
	excluded    map[string]struct{}
	logger      *slog.Logger
}

func New(client kubernetes.Interface, provisioner Provisioner, logger *slog.Logger, opts Options) *Controller {
	if opts.Workers <= 0 {
		opts.Workers = 1
	}
	excluded := make(map[string]struct{}, len(opts.ExcludeNamespaces))
	for _, ns := range opts.ExcludeNamespaces {
		excluded[ns] = struct{}{}
	}
	return &Controller{
		client:      client,
		provisioner: provisioner,
		opts:        opts,
		excluded:    excluded,
		logger:      logger,
	}
}

// Run starts the namespace informer and the workers, and blocks until ctx is
// canceled. Namespaces that already exist when the watcher starts are
// reconciled too, so a restart re-asserts the defaults cluster-wide.
func (c *Controller) Run(ctx context.Context) error {
	factory := informers.NewSharedInformerFactory(c.client, c.opts.ResyncPeriod)
	namespaceInformer := factory.Core().V1().Namespaces().Informer()

	queue := workqueue.NewRateLimitingQueue(workqueue.DefaultControllerRateLimiter())

	if _, err := namespaceInformer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    func(obj any) { c.enqueue(queue, obj) },
		UpdateFunc: func(_, obj any) { c.enqueue(queue, obj) },
		DeleteFunc: func(obj any) {
			// Namespaced resources are garbage collected by Kubernetes when
			// the namespace goes away; there is nothing to clean up here.
			if ns, ok := namespaceFrom(obj); ok {
				c.logger.Info("namespace deleted, skipping", "namespace", ns.Name)
				queue.Forget(ns.Name)
			}
		},
	}); err != nil {
		return fmt.Errorf("registering namespace event handler: %w", err)
	}

	factory.Start(ctx.Done())
	if !cache.WaitForCacheSync(ctx.Done(), namespaceInformer.HasSynced) {
		return ctx.Err()
	}
	c.logger.Info("watching namespaces",
		"resync-period", c.opts.ResyncPeriod.String(),
		"workers", c.opts.Workers,
		"excluded-namespaces", len(c.excluded))

	var wg sync.WaitGroup
	for i := 0; i < c.opts.Workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.runWorker(ctx, queue)
		}()
	}

	<-ctx.Done()
	c.logger.Info("shutting down")
	queue.ShutDown()
	wg.Wait()
	return nil
}

func (c *Controller) enqueue(queue workqueue.RateLimitingInterface, obj any) {
	ns, ok := namespaceFrom(obj)
	if !ok {
		c.logger.Error("received unexpected object on namespace informer", "type", fmt.Sprintf("%T", obj))
		return
	}
	if ns.DeletionTimestamp != nil {
		c.logger.Debug("skipping terminating namespace", "namespace", ns.Name)
		return
	}
	if _, skip := c.excluded[ns.Name]; skip {
		c.logger.Debug("skipping excluded namespace", "namespace", ns.Name)
		return
	}
	queue.Add(ns.Name)
}

func namespaceFrom(obj any) (*corev1.Namespace, bool) {
	if ns, ok := obj.(*corev1.Namespace); ok {
		return ns, true
	}
	if tombstone, ok := obj.(cache.DeletedFinalStateUnknown); ok {
		if ns, ok := tombstone.Obj.(*corev1.Namespace); ok {
			return ns, true
		}
	}
	return nil, false
}

func (c *Controller) runWorker(ctx context.Context, queue workqueue.RateLimitingInterface) {
	for c.processNext(ctx, queue) {
	}
}

func (c *Controller) processNext(ctx context.Context, queue workqueue.RateLimitingInterface) bool {
	key, shutdown := queue.Get()
	if shutdown {
		return false
	}
	defer queue.Done(key)

	namespace, ok := key.(string)
	if !ok {
		c.logger.Error("unexpected queue key", "type", fmt.Sprintf("%T", key))
		return true
	}

	err := c.provisioner.Ensure(ctx, namespace)
	switch {
	case err == nil:
		queue.Forget(namespace)
	case apierrors.IsNotFound(err):
		// The namespace was deleted before it was provisioned; Kubernetes
		// garbage collects its resources, so there is nothing left to do.
		c.logger.Info("namespace no longer exists, skipping", "namespace", namespace)
		queue.Forget(namespace)
	default:
		c.logger.Error("provisioning default resources", "namespace", namespace, "error", err)
		queue.AddRateLimited(namespace)
	}
	return true
}
