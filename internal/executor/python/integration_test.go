package python

import (
	"bytes"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/executor/mock"
	"github.com/rrambul/shardwave/internal/protocol"
)

func TestPythonMatchesMock(t *testing.T) {
	project := filepath.Join("..", "..", "..", "python")
	if _, err := exec.LookPath("uv"); err != nil {
		t.Skip("uv is not installed")
	}
	if _, err := os.Stat(filepath.Join(project, ".venv")); err != nil {
		t.Skip("python/.venv is missing: run uv sync in python/")
	}

	const stage = executor.StageID("matmul/3:4")
	var stderr bytes.Buffer
	w, err := Start(t.Context(), Config{
		// --no-sync: a test must not change the environment.
		Command:    []string{"uv", "run", "--no-sync", "--project", project, "python", "-m", "shardwave_worker"},
		Model:      "matmul",
		Layers:     "3:4",
		Device:     "cpu",
		Stderr:     &stderr,
		closeGrace: patience,
	})
	if err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	defer func() {
		if err := w.Close(); err != nil {
			t.Errorf("Close() error = %v", err)
		}
		if t.Failed() {
			t.Logf("worker stderr:\n%s", stderr.String()) // complete only after Close
		}
	}()

	want := mock.New(stage)
	rng := rand.New(rand.NewPCG(1, 2)) //nolint:gosec // reproducible test data
	for _, shape := range [][]int{{1, 1}, {1, 7}, {5, 16}, {3, 768}, {2, 1024}} {
		in := make([]float32, shape[0]*shape[1])
		for i := range in {
			in[i] = float32(rng.IntN(201) - 100)
		}
		req := executor.Request{Stage: stage, Input: protocol.NewF32(in, shape...)}
		got, err := w.Execute(t.Context(), req)
		if err != nil {
			t.Fatalf("shape %v: worker error = %v", shape, err)
		}
		ref, err := want.Execute(t.Context(), req)
		if err != nil {
			t.Fatalf("shape %v: mock error = %v", shape, err)
		}
		if got.Output.DType != ref.Output.DType || !slices.Equal(got.Output.Shape, ref.Output.Shape) ||
			!bytes.Equal(got.Output.Data, ref.Output.Data) {
			t.Errorf("shape %v: worker and mock differ", shape)
		}
		if got.Compute <= 0 {
			t.Errorf("shape %v: Compute = %v, want it to be positive", shape, got.Compute)
		}
	}

	for name, tc := range map[string]executor.Request{
		"unknown stage": {Stage: "matmul/4:5", Input: protocol.NewF32([]float32{1}, 1, 1)},
		"dtype":         {Stage: stage, Input: protocol.NewI64([]int64{1}, 1, 1)},
		"no width":      {Stage: stage, Input: protocol.NewF32(nil, 1, 0)},
	} {
		_, got := w.Execute(t.Context(), tc)
		_, ref := want.Execute(t.Context(), tc)
		if got == nil || ref == nil || executor.ErrorMessage(0, got).Code != executor.ErrorMessage(0, ref).Code {
			t.Errorf("%s: worker error = %v, mock error = %v, want the same code", name, got, ref)
		}
	}
	if err := w.Release(t.Context(), executor.NewSession()); err != nil {
		t.Errorf("Release() error = %v", err)
	}
}
