package metrics

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
)

// noMembers stands in for the round store: these tests are about what actors report.
type noMembers struct{}

func (noMembers) Live() int         { return 0 }
func (noMembers) Dropped() int      { return 0 }
func (noMembers) Completed() int    { return 0 }
func (noMembers) RoundMembers() int { return 0 }

func mustAdd(t *testing.T, r *Reported, name string, labels map[string]string, value float64) {
	t.Helper()
	if err := r.Add(name, labels, value); err != nil {
		t.Fatalf("add %s: %v", name, err)
	}
}

func rejected(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("got %v; want an error with %q", err, want)
	}
}

func TestReportedCountersAddUp(t *testing.T) {
	m := New(noMembers{})
	defect := map[string]string{"character": "Defect"}
	mustAdd(t, m.Reported, "episodes_total", defect, 2)
	mustAdd(t, m.Reported, "episodes_total", defect, 3)
	mustAdd(t, m.Reported, "episodes_total", map[string]string{"character": "Silent"}, 1)

	exposed := `
# HELP episodes_total Reported by actors or the learner.
# TYPE episodes_total counter
episodes_total{character="Defect"} 5
episodes_total{character="Silent"} 1
`
	if err := testutil.GatherAndCompare(m.Registry, strings.NewReader(exposed), "episodes_total"); err != nil {
		t.Fatal(err)
	}
}

func TestReportedGaugesKeepTheLastValue(t *testing.T) {
	m := New(noMembers{})
	for _, loss := range []float64{0.5, 0.25} {
		if err := m.Reported.Set("learner_value_loss", nil, loss); err != nil {
			t.Fatal(err)
		}
	}

	exposed := `
# HELP learner_value_loss Reported by actors or the learner.
# TYPE learner_value_loss gauge
learner_value_loss 0.25
`
	if err := testutil.GatherAndCompare(m.Registry, strings.NewReader(exposed), "learner_value_loss"); err != nil {
		t.Fatal(err)
	}
}

func TestAReportedNameKeepsItsKindAndLabels(t *testing.T) {
	m := New(noMembers{})
	mustAdd(t, m.Reported, "episodes_total", map[string]string{"character": "Defect"}, 1)

	rejected(t, m.Reported.Set("episodes_total", map[string]string{"character": "Defect"}, 1), "is a counter, not a gauge")
	rejected(t, m.Reported.Add("episodes_total", map[string]string{"class": "Defect"}, 1), "has labels [character]")
	rejected(t, m.Reported.Add("episodes_total", nil, 1), "has labels [character]")
}

func TestBadReportsAreRejected(t *testing.T) {
	r := New(noMembers{}).Reported

	rejected(t, r.Add("episodes_total", nil, -1), "can't go down")
	rejected(t, r.Add("episodes total", nil, 1), "isn't a valid metric name")
	rejected(t, r.Add("coordinator_rounds_acked_total", nil, 1), "the coordinator's own")
	rejected(t, r.Add("x_total", map[string]string{"__name__": "y"}, 1), "isn't a valid label name")
	rejected(t, r.Add("x_total", map[string]string{"card": strings.Repeat("a", 101)}, 1), "over 100 characters")
	rejected(t, r.Set("x", nil, math.NaN()), "finite")
}

func TestTooManySeriesForOneNameAreRejected(t *testing.T) {
	r := New(noMembers{}).Reported
	for i := range MaxSeriesPerName {
		mustAdd(t, r, "cards_total", map[string]string{"card": fmt.Sprint(i)}, 1)
	}

	rejected(t, r.Add("cards_total", map[string]string{"card": "one more"}, 1), "the most allowed")
	mustAdd(t, r, "cards_total", map[string]string{"card": "0"}, 1) // an existing series still counts
}

func TestTooManyNamesAreRejected(t *testing.T) {
	r := New(noMembers{}).Reported
	for i := range MaxReportedNames {
		mustAdd(t, r, fmt.Sprintf("name_%d_total", i), nil, 1)
	}

	rejected(t, r.Add("one_more_total", nil, 1), "the most allowed")
}
