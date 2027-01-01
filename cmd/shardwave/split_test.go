package main

import (
	"io"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/pipeline"
)

func TestSplitByMemory(t *testing.T) {
	tests := []struct {
		name   string
		layers int
		memory string
		want   []string
	}{
		{"one machine", 12, "local=24", []string{"m/0:12"}},
		{"equal memory", 12, "local=8,b:1=8,c:1=8", []string{"m/0:4", "m/4:8", "m/8:12"}},
		{"unequal memory", 12, "local=24,b:1=12", []string{"m/0:8", "m/8:12"}},
		{"smaller machine first", 12, "a:1=12,local=24", []string{"m/0:4", "m/4:12"}},
		{"fractional memory", 12, "local=7.5,b:1=2.5", []string{"m/0:9", "m/9:12"}},
		// 1.4, 2.8 and 5.8 layers: the two largest fractions are rounded up.
		{"largest remainders", 10, "local=7,b:1=14,c:1=29", []string{"m/0:1", "m/1:4", "m/4:10"}},
		// 1 1/3, 3 1/3 and 3 1/3 layers: floats would see different fractions.
		{"equal remainders", 8, "local=4,b:1=10,c:1=10", []string{"m/0:2", "m/2:5", "m/5:8"}},
		{"share below one layer", 100, "local=999,b:1=1", []string{"m/0:99", "m/99:100"}},
		// c has 1.1 of 10 layers, but less than one of the 8 after a and b.
		{"share that falls below one layer", 10, "a:1=1,b:1=1,c:1=11,local=87", []string{"m/0:1", "m/1:2", "m/2:3", "m/3:10"}},
		{"as many machines as layers", 3, "local=1,b:1=1000,c:1=10", []string{"m/0:1", "m/1:2", "m/2:3"}},
		{"extreme memory", 4, "local=1e308,b:1=1e308,c:1=1e-308", []string{"m/0:2", "m/2:3", "m/3:4"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			machines, err := parseMachines(tt.memory)
			if err != nil {
				t.Fatal(err)
			}
			var ids []executor.StageID
			var got []string
			for i, p := range splitByMemory("m", tt.layers, machines) {
				if p.where != machines[i].where {
					t.Errorf("stage %d is on %q, want %q", i, p.where, machines[i].where)
				}
				ids = append(ids, p.stage)
				got = append(got, string(p.stage))
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("splitByMemory(%d, %q) = %q, want %q", tt.layers, tt.memory, got, tt.want)
			}
			if err := pipeline.Check(ids); err != nil {
				t.Error(err)
			}
			if last := got[len(got)-1]; !strings.HasSuffix(last, ":"+strconv.Itoa(tt.layers)) {
				t.Errorf("last stage is %q, want it to end at layer %d", last, tt.layers)
			}
		})
	}
}

func TestSplitCommand(t *testing.T) {
	tests := []struct {
		name, layers, memory string
		nodes, stages        string
	}{
		{
			"local and a node", "12", "local=24,192.168.0.7:7001=12",
			"node at 192.168.0.7:7001: --serve gpt2/8:12\n", "gpt2/0:8@local,gpt2/8:12@192.168.0.7:7001",
		},
		{
			"nodes only, one layer each", "2", "[::1]:7001=1,pc:7001=1",
			"node at [::1]:7001: --serve gpt2/0:1\nnode at pc:7001: --serve gpt2/1:2\n", "gpt2/0:1@[::1]:7001,gpt2/1:2@pc:7001",
		},
		{
			"port boundaries", "2", "pc:0001=1,[::1]:65535=1",
			"node at pc:0001: --serve gpt2/0:1\nnode at [::1]:65535: --serve gpt2/1:2\n", "gpt2/0:1@pc:0001,gpt2/1:2@[::1]:65535",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdout strings.Builder
			args := []string{"split", "--model", "gpt2", "--layers", tt.layers, "--memory", tt.memory}
			if got := run(t.Context(), args, &stdout, io.Discard); got != 0 {
				t.Errorf("run(%q) = %d, want 0", args, got)
			}
			if want := tt.nodes + "generate or bench: --stages " + tt.stages + "\n"; stdout.String() != want {
				t.Errorf("run(%q) printed %q, want %q", args, stdout.String(), want)
			}
			if _, err := parsePlacements(tt.stages); err != nil {
				t.Errorf("generate would not take the --stages value: %v", err)
			}
		})
	}
}

func TestSplitUsage(t *testing.T) {
	tests := []struct {
		name, model, layers, memory string
		says                        string
	}{
		{"no model", "", "12", "local=1", `--model is ""`},
		{"model that --stages cannot hold", "a@b", "12", "local=1", `--model is "a@b"`},
		{"no layers", "m", "0", "local=1", "--layers is 0"},
		{"layers not a number", "m", "x", "local=1", "-layers"},
		{"no machines", "m", "12", ",", "--memory is required"},
		{"more machines than layers", "m", "1", "local=1,b:1=1", "2 machines, more than the 1 layers"},
		{"repeated machine", "m", "12", "b:1=1,local=2,b:1=3", `"b:1" is in --memory twice`},
		{"no memory", "m", "12", "local", `"local" does not look like`},
		{"no machine", "m", "12", "=5", `"=5" does not look like`},
		{"no port", "m", "12", "192.168.0.7=5", `"192.168.0.7=5" does not look like`},
		{"empty port", "m", "12", "b:=5", `"b:=5" does not look like`},
		{"zero port", "m", "12", "b:0=5", `address "b:0" needs a port from 1 to 65535`},
		{"oversized port", "m", "12", "[::1]:65536=5", `address "[::1]:65536" needs a port from 1 to 65535`},
		{"named port", "m", "12", "local=1,b:http=5", `address "b:http" needs a port from 1 to 65535`},
		{"negative port", "m", "12", "b:-1=5", `address "b:-1" needs a port from 1 to 65535`},
		{"signed port", "m", "12", "b:+1=5", `address "b:+1" needs a port from 1 to 65535`},
		{"empty host", "m", "12", ":1=5", `":1=5" does not look like`},
		{"host that --stages would take for two", "m", "12", "a+b:1=5", `"a+b:1=5" does not look like`},
		{"empty memory", "m", "12", "local=", `is "", want a number above 0`},
		{"memory with a unit", "m", "12", "local=24GB", `is "24GB", want a number above 0`},
		{"zero memory", "m", "12", "local=0", `is "0", want a number above 0`},
		{"negative memory", "m", "12", "local=-1", `is "-1", want a number above 0`},
		{"infinite memory", "m", "12", "local=inf", `is "inf", want a number above 0`},
		{"NaN memory", "m", "12", "local=nan", `is "nan", want a number above 0`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdout, stderr strings.Builder
			args := []string{"split", "--model", tt.model, "--layers", tt.layers, "--memory", tt.memory}
			if got := run(t.Context(), args, &stdout, &stderr); got != 2 {
				t.Errorf("run(%q) = %d, want 2", args, got)
			}
			if !strings.Contains(stderr.String(), tt.says) {
				t.Errorf("run(%q) printed %q, want it to mention %q", args, stderr.String(), tt.says)
			}
			if stdout.Len() > 0 {
				t.Errorf("run(%q) wrote %q to stdout, want nothing", args, stdout.String())
			}
		})
	}
}
