package resources

import (
	"testing"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

const testNamespace = "production"

func TestForNamespaceReturnsAllDefaultResources(t *testing.T) {
	objs := ForNamespace(testNamespace)
	if len(objs) != 6 {
		t.Fatalf("expected 6 objects, got %d", len(objs))
	}

	want := []struct {
		kind string
		name string
		gvr  string
	}{
		{"LimitRange", "default-limits", "limitranges"},
		{"ResourceQuota", "production-quota", "resourcequotas"},
		{"ServiceAccount", "myapp-sa", "serviceaccounts"},
		{"Role", "myapp-role", "roles"},
		{"RoleBinding", "myapp-rolebinding", "rolebindings"},
		{"NetworkPolicy", "myapp-network-policy", "networkpolicies"},
	}
	for i, w := range want {
		obj := objs[i].Obj
		if obj.GetKind() != w.kind {
			t.Errorf("object %d: kind = %q, want %q", i, obj.GetKind(), w.kind)
		}
		if obj.GetName() != w.name {
			t.Errorf("object %d: name = %q, want %q", i, obj.GetName(), w.name)
		}
		if objs[i].GVR.Resource != w.gvr {
			t.Errorf("object %d: gvr resource = %q, want %q", i, objs[i].GVR.Resource, w.gvr)
		}
		if obj.GetNamespace() != testNamespace {
			t.Errorf("object %d: namespace = %q, want %q", i, obj.GetNamespace(), testNamespace)
		}
	}
}

func TestQuotaNameIsDerivedFromNamespace(t *testing.T) {
	obj := find(t, ForNamespace("staging"), "ResourceQuota")
	if got := obj.GetName(); got != "staging-quota" {
		t.Errorf("quota name = %q, want %q", got, "staging-quota")
	}
}

func TestLimitRangeValues(t *testing.T) {
	obj := find(t, ForNamespace(testNamespace), "LimitRange")

	if got := stringAt(t, obj.Object, "spec", "limits", 0, "type"); got != "Container" {
		t.Errorf("limit type = %q, want Container", got)
	}

	want := map[string][2]string{
		"default":        {"256Mi", "500m"},
		"defaultRequest": {"128Mi", "100m"},
		"max":            {"2Gi", "2"},
	}
	for field, wantValues := range want {
		memory := stringAt(t, obj.Object, "spec", "limits", 0, field, "memory")
		cpu := stringAt(t, obj.Object, "spec", "limits", 0, field, "cpu")
		if memory != wantValues[0] || cpu != wantValues[1] {
			t.Errorf("spec.limits[0].%s = %s/%s, want %s/%s", field, memory, cpu, wantValues[0], wantValues[1])
		}
	}
}

func TestResourceQuotaValues(t *testing.T) {
	obj := find(t, ForNamespace(testNamespace), "ResourceQuota")

	hard, ok, err := unstructured.NestedStringMap(obj.Object, "spec", "hard")
	if err != nil || !ok {
		t.Fatalf("spec.hard: ok=%v err=%v", ok, err)
	}
	want := map[string]string{
		"requests.cpu":           "20",
		"requests.memory":        "40Gi",
		"limits.cpu":             "40",
		"limits.memory":          "80Gi",
		"pods":                   "100",
		"services":               "20",
		"persistentvolumeclaims": "30",
	}
	if len(hard) != len(want) {
		t.Errorf("spec.hard has %d entries, want %d: %v", len(hard), len(want), hard)
	}
	for k, v := range want {
		if hard[k] != v {
			t.Errorf("spec.hard[%q] = %q, want %q", k, hard[k], v)
		}
	}
}

func TestServiceAccount(t *testing.T) {
	obj := find(t, ForNamespace(testNamespace), "ServiceAccount")
	if obj.GetAPIVersion() != "v1" {
		t.Errorf("apiVersion = %q, want v1", obj.GetAPIVersion())
	}
}

func TestRoleGrantsReadOnlyConfigmaps(t *testing.T) {
	obj := find(t, ForNamespace(testNamespace), "Role")

	apiGroups := stringSliceAt(t, obj.Object, "rules", 0, "apiGroups")
	if len(apiGroups) != 1 || apiGroups[0] != "" {
		t.Errorf("apiGroups = %v, want [\"\"]", apiGroups)
	}
	resources := stringSliceAt(t, obj.Object, "rules", 0, "resources")
	if len(resources) != 1 || resources[0] != "configmaps" {
		t.Errorf("resources = %v, want [configmaps]", resources)
	}
	verbs := stringSliceAt(t, obj.Object, "rules", 0, "verbs")
	if len(verbs) != 2 || verbs[0] != "get" || verbs[1] != "list" {
		t.Errorf("verbs = %v, want [get list]", verbs)
	}
}

func TestRoleBindingWiring(t *testing.T) {
	obj := find(t, ForNamespace(testNamespace), "RoleBinding")

	subject := mapAt(t, obj.Object, "subjects", 0)
	if subject["kind"] != "ServiceAccount" || subject["name"] != "myapp-sa" || subject["namespace"] != testNamespace {
		t.Errorf("subject = %v, want ServiceAccount myapp-sa in %s", subject, testNamespace)
	}

	roleRef, ok, err := unstructured.NestedStringMap(obj.Object, "roleRef")
	if err != nil || !ok {
		t.Fatalf("roleRef: ok=%v err=%v", ok, err)
	}
	if roleRef["kind"] != "Role" || roleRef["apiGroup"] != "rbac.authorization.k8s.io" || roleRef["name"] != "myapp-role" {
		t.Errorf("roleRef = %v, want Role/myapp-role in rbac.authorization.k8s.io", roleRef)
	}
}

func TestNetworkPolicy(t *testing.T) {
	obj := find(t, ForNamespace(testNamespace), "NetworkPolicy")

	podSelector, ok, err := unstructured.NestedStringMap(obj.Object, "spec", "podSelector", "matchLabels")
	if err != nil || !ok || podSelector["app"] != "myapp" {
		t.Errorf("spec.podSelector.matchLabels = %v (ok=%v, err=%v), want app=myapp", podSelector, ok, err)
	}

	policyTypes := stringSliceAt(t, obj.Object, "spec", "policyTypes")
	if len(policyTypes) != 2 || policyTypes[0] != "Ingress" || policyTypes[1] != "Egress" {
		t.Errorf("spec.policyTypes = %v, want [Ingress Egress]", policyTypes)
	}

	ingressFrom := mapAt(t, obj.Object, "spec", "ingress", 0, "from", 0, "podSelector", "matchLabels")
	if ingressFrom["app"] != "nginx-ingress" {
		t.Errorf("ingress from podSelector = %v, want app=nginx-ingress", ingressFrom)
	}
	if got := int64At(t, obj.Object, "spec", "ingress", 0, "ports", 0, "port"); got != 3000 {
		t.Errorf("ingress port = %d, want 3000", got)
	}
	if got := stringAt(t, obj.Object, "spec", "ingress", 0, "ports", 0, "protocol"); got != "TCP" {
		t.Errorf("ingress protocol = %q, want TCP", got)
	}

	egressTo := mapAt(t, obj.Object, "spec", "egress", 0, "to", 0, "podSelector", "matchLabels")
	if egressTo["app"] != "postgres" {
		t.Errorf("first egress to podSelector = %v, want app=postgres", egressTo)
	}
	if got := int64At(t, obj.Object, "spec", "egress", 0, "ports", 0, "port"); got != 5432 {
		t.Errorf("first egress port = %d, want 5432", got)
	}

	// The second egress rule allows DNS to any namespace.
	nsSelector := mapAt(t, obj.Object, "spec", "egress", 1, "to", 0, "namespaceSelector")
	if len(nsSelector) != 0 {
		t.Errorf("second egress namespaceSelector = %v, want empty (match all)", nsSelector)
	}
	if got := int64At(t, obj.Object, "spec", "egress", 1, "ports", 0, "port"); got != 53 {
		t.Errorf("second egress port = %d, want 53", got)
	}
	if got := stringAt(t, obj.Object, "spec", "egress", 1, "ports", 0, "protocol"); got != "UDP" {
		t.Errorf("second egress protocol = %q, want UDP", got)
	}
}

func find(t *testing.T, objs []Object, kind string) *unstructured.Unstructured {
	t.Helper()
	for _, obj := range objs {
		if obj.Obj.GetKind() == kind {
			return obj.Obj
		}
	}
	t.Fatalf("no %s in objects", kind)
	return nil
}

// at walks obj through path, where string segments index maps and int
// segments index lists.
func at(t *testing.T, obj map[string]any, path ...any) any {
	t.Helper()
	var current any = obj
	for _, segment := range path {
		switch node := current.(type) {
		case map[string]any:
			child, ok := node[segment.(string)]
			if !ok {
				t.Fatalf("at %v: missing key %v", path, segment)
			}
			current = child
		case []any:
			current = node[segment.(int)]
		default:
			t.Fatalf("at %v: %T has no child at %v", path, current, segment)
		}
	}
	return current
}

func stringAt(t *testing.T, obj map[string]any, path ...any) string {
	t.Helper()
	value := at(t, obj, path...)
	s, ok := value.(string)
	if !ok {
		t.Fatalf("at %v: want string, got %T", path, value)
	}
	return s
}

func int64At(t *testing.T, obj map[string]any, path ...any) int64 {
	t.Helper()
	value := at(t, obj, path...)
	i, ok := value.(int64)
	if !ok {
		t.Fatalf("at %v: want int64, got %T", path, value)
	}
	return i
}

func mapAt(t *testing.T, obj map[string]any, path ...any) map[string]any {
	t.Helper()
	value := at(t, obj, path...)
	m, ok := value.(map[string]any)
	if !ok {
		t.Fatalf("at %v: want map, got %T", path, value)
	}
	return m
}

func stringSliceAt(t *testing.T, obj map[string]any, path ...any) []string {
	t.Helper()
	value := at(t, obj, path...)
	list, ok := value.([]any)
	if !ok {
		t.Fatalf("at %v: want list, got %T", path, value)
	}
	out := make([]string, 0, len(list))
	for _, item := range list {
		s, ok := item.(string)
		if !ok {
			t.Fatalf("at %v: want string items, got %T", path, item)
		}
		out = append(out, s)
	}
	return out
}
