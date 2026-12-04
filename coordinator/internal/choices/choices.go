// Package choices ranks items by how often callers pick each over the others.
//
// A caller reports a choice: from these options, this one was picked. The
// coordinator knows nothing about what the items are (cards, in Slay the
// Spire); it ranks them within each (name, context), e.g. ("sts_card_reward",
// "Defect"), so preferences carry across offers: if a is picked over b, and b
// over d, then a ranks above d even if a and d were never offered together.
//
// The ranking is a Bradley-Terry model: every item has a strength p, and an
// item is picked over another with probability p_a / (p_a + p_b). A pick of one
// option counts as a win over each of the others. Two adjustments:
//
//   - A prior: every item starts with a few imaginary draws (wins and losses)
//     against an average item. A card offered three times barely moves from
//     the middle; one offered three hundred times sits where its picks put it.
//   - Decay: the policy's taste changes as it trains, so older picks count
//     for less. Each new version of the weights multiplies every count by
//     0.5^(1/half-life), so a pick half-life versions old counts half.
//
// Scores are published as the probability of being picked over an average item:
// 0.5 is average, 0.8 is picked over an average item 4 times in 5.
package choices

import (
	"context"
	"errors"
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
)

// Limits, so a buggy caller can't grow the coordinator's memory or Prometheus without bound.
const (
	MaxRankings         = 50  // distinct (name, context) pairs
	MaxItemsPerRanking  = 500 // distinct items within one
	MaxOptionsPerChoice = 20
	MaxStringLength     = 100
)

// PriorGames is how many imaginary wins (and as many losses) every item has
// against an average item before any real pick.
const PriorGames = 2.0

var validName = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z0-9_]*$`)

type key struct{ name, context string }

// ranking is the decayed pick counts of one (name, context).
type ranking struct {
	index   map[string]int // item -> its row/column
	items   []string
	wins    [][]float64 // wins[i][j]: picks of i while j was also offered
	offered []float64
	picked  []float64
}

func (r *ranking) item(name string) int {
	if i, ok := r.index[name]; ok {
		return i
	}
	i := len(r.items)
	r.index[name] = i
	r.items = append(r.items, name)
	for row := range r.wins {
		r.wins[row] = append(r.wins[row], 0)
	}
	r.wins = append(r.wins, make([]float64, i+1))
	r.offered = append(r.offered, 0)
	r.picked = append(r.picked, 0)
	return i
}

func (r *ranking) scale(factor float64) {
	for i := range r.items {
		r.offered[i] *= factor
		r.picked[i] *= factor
		for j := range r.items {
			r.wins[i][j] *= factor
		}
	}
}

// Score is one item's place in its ranking, as of the last fit.
type Score struct {
	Name, Context, Item string
	Score               float64 // probability of being picked over an average item
	Offered, Picked     float64 // decayed counts
}

// Ranker is safe to use from many goroutines.
type Ranker struct {
	halfLife float64 // in versions

	mu       sync.Mutex
	rankings map[key]*ranking
	runID    string
	version  int64
	scores   []Score // from the last Fit, what Prometheus is shown
}

// New makes a Ranker whose picks count half after halfLife versions.
func New(halfLife float64) *Ranker {
	return &Ranker{halfLife: halfLife, rankings: map[key]*ranking{}}
}

// Record adds one choice: chosen was picked from options.
func (r *Ranker) Record(name, context, chosen string, options []string) error {
	if err := check(name, context, chosen, options); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	k := key{name, context}
	rk := r.rankings[k]
	if rk == nil {
		if len(r.rankings) >= MaxRankings {
			return fmt.Errorf("%s/%s: already %d rankings, the most allowed", name, context, MaxRankings)
		}
		rk = &ranking{index: map[string]int{}}
		r.rankings[k] = rk
	}
	added := 0
	for _, option := range options {
		if _, ok := rk.index[option]; !ok {
			added++
		}
	}
	if len(rk.items)+added > MaxItemsPerRanking {
		return fmt.Errorf("%s/%s: over %d items, the most allowed", name, context, MaxItemsPerRanking)
	}

	c := rk.item(chosen)
	rk.picked[c]++
	for _, option := range options {
		o := rk.item(option)
		rk.offered[o]++
		if o != c {
			rk.wins[c][o]++
		}
	}
	return nil
}

// NewVersion is called with every newly published version of the weights.
// Within a training run, it decays every count by one step per version gained.
// A new run starts every ranking over: its policy has nothing to do with the old one.
func (r *Ranker) NewVersion(runID string, version int64) {
	r.mu.Lock()
	defer r.mu.Unlock()

	switch {
	case runID != r.runID:
		r.rankings = map[key]*ranking{}
		r.scores = nil
	case version > r.version && r.halfLife > 0:
		factor := math.Pow(0.5, float64(version-r.version)/r.halfLife)
		for _, rk := range r.rankings {
			rk.scale(factor)
		}
	}
	r.runID, r.version = runID, version
}

// Fit recomputes every ranking's scores from the counts.
func (r *Ranker) Fit() {
	// Copied under the lock, fitted outside it: Record shouldn't wait for the fit.
	r.mu.Lock()
	type job struct {
		k  key
		rk ranking
	}
	jobs := make([]job, 0, len(r.rankings))
	for k, rk := range r.rankings {
		copied := ranking{items: slices.Clone(rk.items), offered: slices.Clone(rk.offered),
			picked: slices.Clone(rk.picked), wins: make([][]float64, len(rk.wins))}
		for i := range rk.wins {
			copied.wins[i] = slices.Clone(rk.wins[i])
		}
		jobs = append(jobs, job{k, copied})
	}
	r.mu.Unlock()

	var scores []Score
	for _, j := range jobs {
		for i, strength := range Strengths(j.rk.wins) {
			scores = append(scores, Score{Name: j.k.name, Context: j.k.context, Item: j.rk.items[i],
				Score: strength / (strength + 1), Offered: j.rk.offered[i], Picked: j.rk.picked[i]})
		}
	}

	r.mu.Lock()
	r.scores = scores
	r.mu.Unlock()
}

// Run refits every interval until ctx is done. Run it on its own goroutine.
func (r *Ranker) Run(ctx context.Context, every time.Duration) {
	ticker := time.NewTicker(every)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			r.Fit()
		case <-ctx.Done():
			return
		}
	}
}

// Scores returns the last fit's scores.
func (r *Ranker) Scores() []Score {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.scores)
}

// Strengths fits Bradley-Terry strengths to wins (wins[i][j]: times i beat j),
// with PriorGames imaginary wins and losses for each item against an average
// item of strength 1. Uses the standard minorize-maximize iteration (Hunter, 2004):
//
//	p_i <- (wins of i) / sum over opponents j of (games of i against j) / (p_i + p_j)
//
// which climbs the likelihood every step and settles in well under 1000 steps.
func Strengths(wins [][]float64) []float64 {
	n := len(wins)
	p := make([]float64, n)
	for i := range p {
		p[i] = 1
	}
	won := make([]float64, n)
	for i := range n {
		won[i] = PriorGames
		for j := range n {
			won[i] += wins[i][j]
		}
	}
	next := make([]float64, n)
	for range 1000 {
		change := 0.0
		for i := range n {
			denominator := 2 * PriorGames / (p[i] + 1) // the prior's games against the average item
			for j := range n {
				if games := wins[i][j] + wins[j][i]; games > 0 && j != i {
					denominator += games / (p[i] + p[j])
				}
			}
			next[i] = won[i] / denominator
			change = math.Max(change, math.Abs(next[i]-p[i])/p[i])
		}
		p, next = next, p
		if change < 1e-9 {
			break
		}
	}
	return p
}

func check(name, context, chosen string, options []string) error {
	if !validName.MatchString(name) || strings.HasPrefix(name, "coordinator_") {
		return fmt.Errorf("%q isn't a valid ranking name", name)
	}
	if len(options) == 0 || len(options) > MaxOptionsPerChoice {
		return fmt.Errorf("%s: %d options, want 1 to %d", name, len(options), MaxOptionsPerChoice)
	}
	if !slices.Contains(options, chosen) {
		return fmt.Errorf("%s: picked %q, which isn't among the options", name, chosen)
	}
	if len(context) > MaxStringLength {
		return errors.New(name + ": context too long")
	}
	seen := map[string]bool{}
	for _, option := range options {
		if option == "" || len(option) > MaxStringLength {
			return fmt.Errorf("%s: an option is empty or over %d characters", name, MaxStringLength)
		}
		if seen[option] {
			return fmt.Errorf("%s: %q is offered twice", name, option)
		}
		seen[option] = true
	}
	return nil
}

// Collector shows the last fit's scores to Prometheus. Register it with a
// registry; every scrape reads the current scores.
type Collector struct{ Ranker *Ranker }

// Describe sends nothing: the metric names depend on what callers report, so
// the registry treats this as an "unchecked" collector.
func (c Collector) Describe(chan<- *prometheus.Desc) {}

func (c Collector) Collect(metrics chan<- prometheus.Metric) {
	labels := []string{"context", "item"}
	descs := map[string][3]*prometheus.Desc{}
	for _, s := range c.Ranker.Scores() {
		d, ok := descs[s.Name]
		if !ok {
			d = [3]*prometheus.Desc{
				prometheus.NewDesc(s.Name+"_score", "Probability an item is picked over an average one (0.5 = average).", labels, nil),
				prometheus.NewDesc(s.Name+"_offered", "Times an item was offered, older offers decayed.", labels, nil),
				prometheus.NewDesc(s.Name+"_picked", "Times an item was picked, older picks decayed.", labels, nil),
			}
			descs[s.Name] = d
		}
		for i, value := range []float64{s.Score, s.Offered, s.Picked} {
			metrics <- prometheus.MustNewConstMetric(d[i], prometheus.GaugeValue, value, s.Context, s.Item)
		}
	}
}
