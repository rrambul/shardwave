package pipeline

import (
	"errors"
	"math"
	"math/rand/v2"
)

// sampler picks tokens from logits.
type sampler struct {
	temperature float64
	rng         *rand.Rand
}

func newSampler(temperature float64, seed uint64) *sampler {
	return &sampler{
		temperature: temperature,
		rng:         rand.New(rand.NewPCG(seed, 0)), //nolint:gosec // reproducible by seed is the point
	}
}

func (s *sampler) next(logits []float32) (int64, error) {
	best := 0
	for i, l := range logits {
		if math.IsNaN(float64(l)) {
			return 0, errors.New("pipeline: logits contain NaN")
		}
		if l > logits[best] {
			best = i
		}
	}
	top := float64(logits[best])
	if math.IsInf(top, 0) {
		return 0, errors.New("pipeline: the largest logit is infinite")
	}
	if s.temperature == 0 {
		return int64(best), nil
	}

	// The Gumbel-max trick: with this noise, the largest value is a draw from the
	// softmax. A resumed generation has logits that differ by rounding, which
	// changes the token here only if two values nearly tie. In a walk through
	// the cumulative probabilities it would matter at every one of them.
	token, highest := best, math.Inf(-1)
	for i, l := range logits {
		noise := math.Inf(1)
		for math.IsInf(noise, 1) { // from a 0, which would win against any logit
			noise = -math.Log(s.rng.ExpFloat64())
		}
		// Relative to the largest logit, so that the division cannot overflow.
		if v := (float64(l)-top)/s.temperature + noise; v > highest {
			token, highest = i, v
		}
	}
	return int64(token), nil
}
