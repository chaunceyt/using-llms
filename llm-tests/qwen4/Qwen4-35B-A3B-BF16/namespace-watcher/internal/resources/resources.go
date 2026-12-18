// Package resources builds the default objects that are provisioned into
// every watched namespace. Everything is constructed as unstructured so the
// objects can be created through the dynamic client without typed
// dependencies.
package resources

import (
	"fmt"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
)

// Object is a resource to provision together with the GVR needed to address
// it through the dynamic client.
type Object struct {
	GVR schema.GroupVersionResource
	Obj *unstructured.Unstructured
}

// Resource names. The ResourceQuota is named after its namespace
// ("<namespace>-quota"); every other resource uses a fixed name.
const (
	limitRangeName     = "default-limits"
	quotaNameFormat    = "%s-quota"
	serviceAccountName = "myapp-sa"
	roleName           = "myapp-role"
	roleBindingName    = "myapp-rolebinding"
	networkPolicyName  = "myapp-network-policy"
)

var (
	limitRangeGVR     = schema.GroupVersionResource{Version: "v1", Resource: "limitranges"}
	quotaGVR          = schema.GroupVersionResource{Version: "v1", Resource: "resourcequotas"}
	serviceAccountGVR = schema.GroupVersionResource{Version: "v1", Resource: "serviceaccounts"}
	roleGVR           = schema.GroupVersionResource{Group: "rbac.authorization.k8s.io", Version: "v1", Resource: "roles"}
	roleBindingGVR    = schema.GroupVersionResource{Group: "rbac.authorization.k8s.io", Version: "v1", Resource: "rolebindings"}
	networkPolicyGVR  = schema.GroupVersionResource{Group: "networking.k8s.io", Version: "v1", Resource: "networkpolicies"}
)

// ForNamespace returns every default object for the given namespace, in
// dependency order (the service account before the binding that references
// it).
func ForNamespace(namespace string) []Object {
	return []Object{
		{limitRangeGVR, limitRange(namespace)},
		{quotaGVR, resourceQuota(namespace)},
		{serviceAccountGVR, serviceAccount(namespace)},
		{roleGVR, role(namespace)},
		{roleBindingGVR, roleBinding(namespace)},
		{networkPolicyGVR, networkPolicy(namespace)},
	}
}

func limitRange(namespace string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "v1",
		"kind":       "LimitRange",
		"metadata": map[string]any{
			"name":      limitRangeName,
			"namespace": namespace,
		},
		"spec": map[string]any{
			"limits": []any{
				map[string]any{
					"type": "Container",
					"default": map[string]any{
						"memory": "256Mi",
						"cpu":    "500m",
					},
					"defaultRequest": map[string]any{
						"memory": "128Mi",
						"cpu":    "100m",
					},
					"max": map[string]any{
						"memory": "2Gi",
						"cpu":    "2",
					},
				},
			},
		},
	}}
}

func resourceQuota(namespace string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "v1",
		"kind":       "ResourceQuota",
		"metadata": map[string]any{
			"name":      fmt.Sprintf(quotaNameFormat, namespace),
			"namespace": namespace,
		},
		"spec": map[string]any{
			"hard": map[string]any{
				"requests.cpu":           "20",
				"requests.memory":        "40Gi",
				"limits.cpu":             "40",
				"limits.memory":          "80Gi",
				"pods":                   "100",
				"services":               "20",
				"persistentvolumeclaims": "30",
			},
		},
	}}
}

func serviceAccount(namespace string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "v1",
		"kind":       "ServiceAccount",
		"metadata": map[string]any{
			"name":      serviceAccountName,
			"namespace": namespace,
		},
	}}
}

func role(namespace string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "rbac.authorization.k8s.io/v1",
		"kind":       "Role",
		"metadata": map[string]any{
			"name":      roleName,
			"namespace": namespace,
		},
		"rules": []any{
			map[string]any{
				"apiGroups": []any{""},
				"resources": []any{"configmaps"},
				"verbs":     []any{"get", "list"},
			},
		},
	}}
}

func roleBinding(namespace string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "rbac.authorization.k8s.io/v1",
		"kind":       "RoleBinding",
		"metadata": map[string]any{
			"name":      roleBindingName,
			"namespace": namespace,
		},
		"subjects": []any{
			map[string]any{
				"kind":      "ServiceAccount",
				"name":      serviceAccountName,
				"namespace": namespace,
			},
		},
		"roleRef": map[string]any{
			"apiGroup": "rbac.authorization.k8s.io",
			"kind":     "Role",
			"name":     roleName,
		},
	}}
}

func networkPolicy(namespace string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "networking.k8s.io/v1",
		"kind":       "NetworkPolicy",
		"metadata": map[string]any{
			"name":      networkPolicyName,
			"namespace": namespace,
		},
		"spec": map[string]any{
			"podSelector": map[string]any{
				"matchLabels": map[string]any{"app": "myapp"},
			},
			"policyTypes": []any{"Ingress", "Egress"},
			"ingress": []any{
				map[string]any{
					"from": []any{
						map[string]any{
							"podSelector": map[string]any{
								"matchLabels": map[string]any{"app": "nginx-ingress"},
							},
						},
					},
					"ports": []any{
						map[string]any{
							"protocol": "TCP",
							"port":     int64(3000),
						},
					},
				},
			},
			"egress": []any{
				map[string]any{
					"to": []any{
						map[string]any{
							"podSelector": map[string]any{
								"matchLabels": map[string]any{"app": "postgres"},
							},
						},
					},
					"ports": []any{
						map[string]any{
							"protocol": "TCP",
							"port":     int64(5432),
						},
					},
				},
				map[string]any{
					"to": []any{
						map[string]any{
							"namespaceSelector": map[string]any{},
						},
					},
					"ports": []any{
						map[string]any{
							"protocol": "UDP",
							"port":     int64(53),
						},
					},
				},
			},
		},
	}}
}
