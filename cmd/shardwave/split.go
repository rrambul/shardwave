package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/big"
	"net"
	"slices"
	"strconv"
	"strings"

	"github.com/rrambul/shardwave/internal/executor"
)

// machine is where a stage can run, as in placement, and its memory in a unit
// that all machines share.
type machine struct {
	where  string
	memory *big.Rat
}

func runSplit(_ context.Context, args []string, stdout, stderr io.Writer, _ *slog.Logger) error {
	fs := newFlags("split", stderr)
	model := fs.String("model", "", "name of the model, such as gpt2")
	layers := fs.Int("layers", 0, "number of layers of the model, such as 12")
	memory := fs.String("memory", "", "comma-separated machines in stage order, each local=memory or host:port=memory, all in the same unit")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *model == "" || strings.ContainsAny(*model, "@, ") {
		return usageError(fs, fmt.Errorf("--model is %q, want a name such as gpt2", *model))
	}
	if *layers < 1 {
		return usageError(fs, fmt.Errorf("--layers is %d, want at least 1", *layers))
	}
	machines, err := parseMachines(*memory)
	if err != nil {
		return usageError(fs, err)
	}
	if len(machines) > *layers {
		return usageError(fs, fmt.Errorf("--memory has %d machines, more than the %d layers to split", len(machines), *layers))
	}

	plan := splitByMemory(*model, *layers, machines)
	stages := make([]string, len(plan))
	for i, p := range plan {
		stages[i] = string(p.stage) + "@" + p.where
		if p.where != local {
			fmt.Fprintf(stdout, "node at %s: --serve %s\n", p.where, p.stage)
		}
	}
	fmt.Fprintf(stdout, "generate or bench: --stages %s\n", strings.Join(stages, ","))
	return nil
}

func parseMachines(s string) ([]machine, error) {
	var ms []machine
	for _, item := range splitList(s) {
		where, memory, ok := strings.Cut(item, "=")
		if host, port, err := net.SplitHostPort(where); !ok || where != local && (err != nil || host == "" || port == "" || strings.Contains(host, "+")) {
			return nil, fmt.Errorf("machine %q does not look like local=24 or host:port=12", item)
		}
		if where != local {
			if err := checkAddr(where); err != nil {
				return nil, fmt.Errorf("machine %q: %w", item, err)
			}
		}
		n, err := strconv.ParseFloat(memory, 64)
		size := new(big.Rat).SetFloat64(n) // nil if n is not finite
		if err != nil || size == nil || size.Sign() <= 0 {
			return nil, fmt.Errorf("memory of machine %q is %q, want a number above 0", where, memory)
		}
		if slices.ContainsFunc(ms, func(m machine) bool { return m.where == where }) {
			return nil, fmt.Errorf("machine %q is in --memory twice", where)
		}
		ms = append(ms, machine{where: where, memory: size})
	}
	if len(ms) == 0 {
		return nil, errors.New("--memory is required")
	}
	return ms, nil
}

// splitByMemory gives each machine a contiguous range of layers, in the given
// order. It needs at least one machine and at least as many layers as machines.
func splitByMemory(model string, layers int, machines []machine) []placement {
	plan := make([]placement, len(machines))
	first := 0
	for i, n := range shares(layers, machines) {
		plan[i] = placement{
			stage: executor.StageID(fmt.Sprintf("%s/%d:%d", model, first, first+n)),
			where: machines[i].where,
		}
		first += n
	}
	return plan
}

// shares rounds by largest remainder: each machine gets its exact share rounded
// down, and the layers left over go one each to the largest fractions, the
// earlier machine first if equal. A machine whose share is below one layer gets
// one, and the others share the rest.
func shares(layers int, machines []machine) []int {
	total := new(big.Rat)
	order := make([]int, len(machines))
	for i, m := range machines {
		order[i] = i
		total.Add(total, m.memory)
	}
	share := func(i int) *big.Rat {
		s := new(big.Rat).SetInt64(int64(layers))
		return s.Mul(s, machines[i].memory).Quo(s, total)
	}

	counts := make([]int, len(machines))
	// Smallest first: a layer given to one machine can push the next below one.
	slices.SortFunc(order, func(a, b int) int { return machines[a].memory.Cmp(machines[b].memory) })
	for share(order[0]).Cmp(big.NewRat(1, 1)) < 0 {
		counts[order[0]] = 1
		layers--
		total.Sub(total, machines[order[0]].memory)
		order = order[1:]
	}

	left := layers
	fractions := make([]*big.Rat, len(machines))
	for _, i := range order {
		s := share(i)
		whole := new(big.Int).Quo(s.Num(), s.Denom())
		counts[i] = int(whole.Int64())
		left -= counts[i]
		fractions[i] = s.Sub(s, new(big.Rat).SetInt(whole))
	}
	slices.SortFunc(order, func(a, b int) int {
		return cmp.Or(fractions[b].Cmp(fractions[a]), a-b)
	})
	for _, i := range order[:left] {
		counts[i]++
	}
	return counts
}
