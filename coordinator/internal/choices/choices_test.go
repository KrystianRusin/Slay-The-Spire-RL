package choices

import (
	"fmt"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
)

func record(t *testing.T, r *Ranker, times int, chosen string, options ...string) {
	t.Helper()
	for range times {
		if err := r.Record("cards", "Defect", chosen, options); err != nil {
			t.Fatal(err)
		}
	}
}

// scores fits and returns item -> score for ("cards", "Defect").
func scores(r *Ranker) map[string]float64 {
	r.Fit()
	out := map[string]float64{}
	for _, s := range r.Scores() {
		out[s.Item] = s.Score
	}
	return out
}

func TestAPreferenceCarriesAcrossOffers(t *testing.T) {
	r := New(0)
	// a beats b; b beats d and e. a was never offered with d or e.
	record(t, r, 20, "a", "a", "b", "c")
	record(t, r, 20, "b", "b", "d", "e")

	s := scores(r)

	if !(s["a"] > s["b"] && s["b"] > s["d"] && s["b"] > s["e"]) {
		t.Fatalf("want a > b > d, e; got %v", s)
	}
	if s["a"] <= s["d"] {
		t.Fatalf("a should rank above d without ever meeting it: %v", s)
	}
}

func TestARarelyOfferedItemStaysNearAverage(t *testing.T) {
	r := New(0)
	record(t, r, 1, "rare", "rare", "x")       // picked the one time it showed up
	record(t, r, 100, "common", "common", "y") // picked every one of 100 times

	s := scores(r)

	if !(s["rare"] > 0.5 && s["rare"] < 0.7) {
		t.Errorf("one pick should move it only a little above 0.5, got %.3f", s["rare"])
	}
	// Not ~1: beating the same one card 100 times shows it's far better than
	// that card, and the prior pulls both toward average. ~0.89 is still clearly high.
	if s["common"] < 0.85 {
		t.Errorf("100 picks out of 100 should score high, got %.3f", s["common"])
	}
}

func TestSkipRanksLikeAnyOtherOption(t *testing.T) {
	r := New(0)
	record(t, r, 10, "Skip", "bad", "worse", "Skip")

	s := scores(r)

	if !(s["Skip"] > s["bad"] && s["Skip"] > s["worse"]) {
		t.Fatalf("cards it skips should rank below Skip: %v", s)
	}
}

func TestOlderPicksCountLessEachVersion(t *testing.T) {
	r := New(2) // a half-life of 2 versions
	r.NewVersion("run-a", 10)
	record(t, r, 8, "a", "a", "b")

	r.NewVersion("run-a", 12)
	r.Fit()

	for _, s := range r.Scores() {
		if s.Item == "a" && (s.Picked != 4 || s.Offered != 4) {
			t.Fatalf("after one half-life a's 8 picks should count 4; got picked=%v offered=%v", s.Picked, s.Offered)
		}
	}
}

func TestANewTrainingRunStartsOver(t *testing.T) {
	r := New(2)
	r.NewVersion("run-a", 10)
	record(t, r, 8, "a", "a", "b")
	r.Fit()

	r.NewVersion("run-b", 0)

	if got := r.Scores(); len(got) != 0 {
		t.Fatalf("a new run should have no scores; got %v", got)
	}
}

func TestBadChoicesAreRejected(t *testing.T) {
	r := New(0)
	for _, c := range []struct {
		name, chosen string
		options      []string
		want         string
	}{
		{"cards", "z", []string{"a", "b"}, "isn't among the options"},
		{"cards", "a", []string{"a", "a"}, "offered twice"},
		{"cards", "a", nil, "options"},
		{"bad name", "a", []string{"a"}, "valid ranking name"},
		{"coordinator_x", "a", []string{"a"}, "valid ranking name"},
	} {
		err := r.Record(c.name, "Defect", c.chosen, c.options)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("Record(%q, %q, %v) = %v; want an error with %q", c.name, c.chosen, c.options, err, c.want)
		}
	}
}

func TestTooManyItemsInARankingAreRejected(t *testing.T) {
	r := New(0)
	for i := range MaxItemsPerRanking {
		record(t, r, 1, fmt.Sprint(i), fmt.Sprint(i))
	}

	if err := r.Record("cards", "Defect", "new", []string{"new"}); err == nil {
		t.Fatal("one item over the limit should be rejected")
	}
	record(t, r, 1, "0", "0") // a known item still counts
}

func TestScoresAreShownToPrometheus(t *testing.T) {
	r := New(0)
	record(t, r, 3, "a", "a", "b")
	r.Fit()
	registry := prometheus.NewRegistry()
	registry.MustRegister(Collector{r})

	if n, err := testutil.GatherAndCount(registry, "cards_score", "cards_offered", "cards_picked"); err != nil || n != 6 {
		t.Fatalf("want 3 metrics for each of 2 items, got %d (%v)", n, err)
	}
}
