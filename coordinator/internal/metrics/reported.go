package metrics

import (
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/prometheus/client_golang/prometheus"
)

// Limits on what callers may report, so a buggy one can't flood Prometheus:
// every distinct set of label values is a time series it stores forever.
const (
	MaxReportedNames     = 200  // distinct metric names
	MaxSeriesPerName     = 2000 // distinct label-value sets per name
	MaxLabelValueLength  = 100
	maxLabelNamesPerStat = 10
)

// Names Prometheus accepts for metrics and labels (the classic rule).
var validName = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z0-9_]*$`)

// Prefixes of the coordinator's own metrics: callers can't report under them.
var reservedPrefixes = []string{"coordinator_", "go_", "process_", "promhttp_"}

// Reported turns numbers that actors and the learner send (ReportStats) into
// Prometheus metrics. It knows nothing about what they mean: the first report
// of a name decides whether it is a counter or a gauge and which label names it
// has, and later reports must match.
//
// Safe to use from many goroutines.
type Reported struct {
	registry prometheus.Registerer

	mu       sync.Mutex
	families map[string]*family
}

// family is every series of one reported metric name.
type family struct {
	counter  bool
	labels   []string // label names, sorted
	counters *prometheus.CounterVec
	gauges   *prometheus.GaugeVec
	series   map[string]bool // label values seen, joined; for the per-name limit
}

func newReported(registry prometheus.Registerer) *Reported {
	return &Reported{registry: registry, families: map[string]*family{}}
}

// Add adds value (how much the counter went up since the caller's last report) to a counter.
func (r *Reported) Add(name string, labels map[string]string, value float64) error {
	if value < 0 {
		return fmt.Errorf("%s: a counter can't go down (got %v)", name, value)
	}
	return r.record(true, name, labels, value)
}

// Set sets a gauge to value.
func (r *Reported) Set(name string, labels map[string]string, value float64) error {
	return r.record(false, name, labels, value)
}

func (r *Reported) record(counter bool, name string, labels map[string]string, value float64) error {
	if err := check(name, labels, value); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	f, err := r.family(counter, name, labels)
	if err != nil {
		return err
	}
	if f.counter != counter {
		kind := map[bool]string{true: "a counter", false: "a gauge"}
		return fmt.Errorf("%s is %s, not %s", name, kind[f.counter], kind[counter])
	}
	if !slices.Equal(f.labels, sortedKeys(labels)) {
		return fmt.Errorf("%s has labels %v, got %v", name, f.labels, sortedKeys(labels))
	}

	values := make([]string, len(f.labels))
	for i, label := range f.labels {
		values[i] = labels[label]
	}
	key := strings.Join(values, "\xff") // a byte no label value contains
	if !f.series[key] {
		if len(f.series) >= MaxSeriesPerName {
			return fmt.Errorf("%s already has %d series, the most allowed", name, MaxSeriesPerName)
		}
		f.series[key] = true
	}
	if counter {
		f.counters.WithLabelValues(values...).Add(value)
	} else {
		f.gauges.WithLabelValues(values...).Set(value)
	}
	return nil
}

// family returns name's family, making and registering it on its first report.
// Called with r.mu held.
func (r *Reported) family(counter bool, name string, labels map[string]string) (*family, error) {
	if f := r.families[name]; f != nil {
		return f, nil
	}
	if len(r.families) >= MaxReportedNames {
		return nil, fmt.Errorf("%s: already %d reported names, the most allowed", name, MaxReportedNames)
	}
	f := &family{counter: counter, labels: sortedKeys(labels), series: map[string]bool{}}
	help := "Reported by actors or the learner."
	var collector prometheus.Collector
	if counter {
		f.counters = prometheus.NewCounterVec(prometheus.CounterOpts{Name: name, Help: help}, f.labels)
		collector = f.counters
	} else {
		f.gauges = prometheus.NewGaugeVec(prometheus.GaugeOpts{Name: name, Help: help}, f.labels)
		collector = f.gauges
	}
	if err := r.registry.Register(collector); err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	r.families[name] = f
	return f, nil
}

// check refuses names, labels and values Prometheus can't take or we don't allow.
func check(name string, labels map[string]string, value float64) error {
	if !validName.MatchString(name) {
		return fmt.Errorf("%q isn't a valid metric name", name)
	}
	for _, prefix := range reservedPrefixes {
		if strings.HasPrefix(name, prefix) {
			return fmt.Errorf("%s: names starting %q are the coordinator's own", name, prefix)
		}
	}
	if len(labels) > maxLabelNamesPerStat {
		return fmt.Errorf("%s: %d labels, at most %d", name, len(labels), maxLabelNamesPerStat)
	}
	for label, labelValue := range labels {
		if !validName.MatchString(label) || strings.HasPrefix(label, "__") {
			return fmt.Errorf("%s: %q isn't a valid label name", name, label)
		}
		if len(labelValue) > MaxLabelValueLength {
			return fmt.Errorf("%s: label %s is over %d characters", name, label, MaxLabelValueLength)
		}
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return errors.New(name + ": value must be a finite number")
	}
	return nil
}

func sortedKeys(labels map[string]string) []string {
	keys := make([]string, 0, len(labels))
	for key := range labels {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}
