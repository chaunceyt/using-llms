// Command namespace-watcher watches for namespace creation and initializes
// each namespace with a default resource set: a LimitRange, a ResourceQuota,
// a read-only ServiceAccount/Role/RoleBinding, and a NetworkPolicy.
package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"k8s.io/client-go/dynamic"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"

	"namespace-watcher/internal/controller"
	"namespace-watcher/internal/provisioner"
)

func main() {
	var (
		kubeconfig   string
		resyncPeriod time.Duration
		workers      int
		excludeRaw   string
		verbose      bool
	)
	flag.StringVar(&kubeconfig, "kubeconfig", "",
		"path to kubeconfig; when empty the in-cluster config is tried first, then ~/.kube/config")
	flag.DurationVar(&resyncPeriod, "resync-period", time.Hour,
		"how often existing namespaces are re-reconciled so changed defaults converge; 0 disables resyncing")
	flag.IntVar(&workers, "workers", 2, "number of concurrent namespace workers")
	flag.StringVar(&excludeRaw, "exclude-namespaces", "kube-system,kube-public,kube-node-lease",
		"comma-separated namespaces to skip; set to \"\" to provision every namespace")
	flag.BoolVar(&verbose, "v", false, "enable debug logging")
	flag.Parse()

	level := slog.LevelInfo
	if verbose {
		level = slog.LevelDebug
	}
	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level}))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	cfg, err := loadRESTConfig(kubeconfig)
	if err != nil {
		logger.Error("unable to load kubernetes config", "error", err)
		os.Exit(1)
	}

	clientset, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		logger.Error("unable to create kubernetes clientset", "error", err)
		os.Exit(1)
	}
	dynamicClient, err := dynamic.NewForConfig(cfg)
	if err != nil {
		logger.Error("unable to create dynamic client", "error", err)
		os.Exit(1)
	}

	ctrl := controller.New(clientset, provisioner.New(dynamicClient, logger), logger, controller.Options{
		ResyncPeriod:      resyncPeriod,
		Workers:           workers,
		ExcludeNamespaces: splitNamespaces(excludeRaw),
	})

	if err := ctrl.Run(ctx); err != nil && !errors.Is(err, context.Canceled) {
		logger.Error("namespace watcher failed", "error", err)
		os.Exit(1)
	}
}

// loadRESTConfig prefers the in-cluster config, falling back to the default
// kubeconfig loading rules (~/.kube/config, KUBECONFIG, ...) so local runs
// work without flags.
func loadRESTConfig(kubeconfig string) (*rest.Config, error) {
	if kubeconfig != "" {
		return clientcmd.BuildConfigFromFlags("", kubeconfig)
	}
	if cfg, err := rest.InClusterConfig(); err == nil {
		return cfg, nil
	}
	loadingRules := clientcmd.NewDefaultClientConfigLoadingRules()
	return clientcmd.NewNonInteractiveDeferredLoadingClientConfig(
		loadingRules, &clientcmd.ConfigOverrides{},
	).ClientConfig()
}

func splitNamespaces(raw string) []string {
	var namespaces []string
	for _, ns := range strings.Split(raw, ",") {
		if ns = strings.TrimSpace(ns); ns != "" {
			namespaces = append(namespaces, ns)
		}
	}
	return namespaces
}
