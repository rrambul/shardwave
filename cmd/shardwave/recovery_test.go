package main

import (
	"cmp"
	"context"
	"fmt"
	"math/rand/v2"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// These tests run the real binary with real Python workers on tiny models, and
// break something while a text is being generated. Whatever it is, the text
// must be the one of an undisturbed run.

const (
	prompt    = "The capital of France is"
	maxTokens = "2000" // two seconds or more, of which the first 5% come before the break
)

// Set by TestMain.
var (
	repoRoot string
	shared   string // directory of what the tests make only once
)

func TestMain(m *testing.M) {
	if mode := os.Getenv(fakeEnv); mode != "" {
		if err := fakeWorker(mode); err != nil {
			fmt.Fprintln(os.Stderr, "fake worker:", err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(runTests(m))
}

func runTests(m *testing.M) int {
	var err error
	if repoRoot, err = filepath.Abs(filepath.Join("..", "..")); err == nil {
		shared, err = os.MkdirTemp("", "shardwave-test-")
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	defer func() { _ = os.RemoveAll(shared) }() // the system cleans up what is left
	nextPort.Store(rand.Uint32N(12000))         //nolint:gosec // G404: only to stay clear of other runs of these tests
	return m.Run()
}

func requireWorker(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("uv"); err != nil {
		t.Skip("uv is not installed")
	}
	if _, err := os.Stat(filepath.Join(repoRoot, "python", ".venv")); err != nil {
		t.Skip("python/.venv is missing: run make sync-python")
	}
}

var makeModels = sync.OnceValues(func() (string, error) {
	dir := filepath.Join(shared, "hub")
	return dir, inRepo("uv", "run", "--no-sync", "--project", "python", "python", "python/tests/tiny_hub.py", dir)
})

var buildBinary = sync.OnceValues(func() (string, error) {
	path := filepath.Join(shared, "shardwave")
	if runtime.GOOS == "windows" {
		path += ".exe"
	}
	args := []string{"build", "-o", path}
	if info, ok := debug.ReadBuildInfo(); ok && slices.Contains(info.Settings, debug.BuildSetting{Key: "-race", Value: "true"}) {
		args = append(args, "-race")
	}
	return path, inRepo("go", append(args, "./cmd/shardwave")...)
})

func inRepo(name string, args ...string) error {
	cmd := exec.CommandContext(context.Background(), name, args...) //nolint:gosec // the commands above
	cmd.Dir = repoRoot
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("%s: %w\n%s", cmd, err, out)
	}
	return nil
}

// workerEnv makes workers load the tiny models, and neither download anything
// nor change the Python environment.
func workerEnv(t *testing.T) []string {
	t.Helper()
	hub, err := makeModels()
	if err != nil {
		t.Fatal(err)
	}
	return []string{
		"HF_HUB_CACHE=" + hub, "HF_HUB_OFFLINE=1", "UV_NO_SYNC=1",
		"OMP_NUM_THREADS=1", // or the workers of all tests crowd out one another
	}
}

// command is a running shardwave process.
type command struct {
	cmd            *exec.Cmd
	stdout, stderr logBuffer
	exited         chan struct{}
	descendants    descendants
}

// start runs shardwave until the test ends, and then checks that it stops when
// asked to, and that it leaves no process behind.
func start(t *testing.T, args ...string) *command {
	t.Helper()
	binary, err := buildBinary()
	if err != nil {
		t.Fatal(err)
	}
	// Not killed with t.Context(): the cleanup asks it to stop.
	c := &command{
		cmd:    exec.CommandContext(context.WithoutCancel(t.Context()), binary, args...), //nolint:gosec // the binary under test
		exited: make(chan struct{}),
	}
	c.cmd.Dir = repoRoot // where the python project is found
	c.cmd.Env = append(os.Environ(), append(workerEnv(t), "GORACE="+noExitDelay)...)
	c.cmd.Stdout, c.cmd.Stderr = &c.stdout, &c.stderr
	c.descendants = startTracked(t, c.cmd)
	go func() {
		defer close(c.exited)
		_ = c.cmd.Wait() // the outcome is in ProcessState
	}()
	t.Cleanup(func() {
		select {
		case <-c.exited:
		default:
			interrupt(t, c)
		}
		c.awaitExit(t)
		c.descendants.awaitAllGone(t)
		if t.Failed() {
			t.Logf("shardwave %q (%s) printed %q and logged:\n%s", args, c.cmd.ProcessState, &c.stdout, &c.stderr)
		}
	})
	return c
}

// awaitExit returns the exit status, or -1 if the process was killed.
func (c *command) awaitExit(t *testing.T) int {
	t.Helper()
	c.stderr.await(t, c.exited, "exit", func(string) bool {
		select {
		case <-c.exited:
			return true
		default:
			return false
		}
	})
	return c.cmd.ProcessState.ExitCode()
}

func (c *command) awaitLog(t *testing.T, part string) {
	t.Helper()
	c.stderr.await(t, c.exited, fmt.Sprintf("%q in the log", part), func(log string) bool { return strings.Contains(log, part) })
}

// kill is kill -9, which gives the process no chance to say goodbye.
func (c *command) kill(t *testing.T) {
	t.Helper()
	if err := c.cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	c.awaitExit(t)
}

// killProcess is kill, for a process that the test did not start itself.
func killProcess(t *testing.T, pid int) {
	t.Helper()
	p, err := os.FindProcess(pid)
	if err != nil {
		t.Fatal(err)
	}
	if err := p.Kill(); err != nil {
		t.Fatalf("kill %d: %v", pid, err)
	}
}

var nextPort atomic.Uint32

// freeAddr returns an address for a node that is going to be restarted there.
// Its port is below those that systems hand out by themselves, so that nobody
// takes it while the node is down.
func freeAddr(t *testing.T) string {
	t.Helper()
	for {
		addr := fmt.Sprintf("127.0.0.1:%d", 20000+nextPort.Add(1)%12000)
		var lc net.ListenConfig
		if ln, err := lc.Listen(t.Context(), "tcp", addr); err == nil {
			_ = ln.Close() // nothing was accepted
			return addr
		}
	}
}

// startServing runs a node and returns once it accepts peers.
func startServing(t *testing.T, addr string, args ...string) *command {
	t.Helper()
	c := start(t, append([]string{"node", "--device", "cpu", "--listen", addr}, args...)...)
	c.stderr.await(t, c.exited, "address in the log", listening)
	return c
}

// reference is what generate prints when nothing breaks.
type reference struct {
	mu   sync.Mutex
	text string // empty until the first test needs it
}

var references sync.Map // from model and arguments to *reference

func undisturbed(t *testing.T, model string, args []string) string {
	t.Helper()
	v, _ := references.LoadOrStore(fmt.Sprint(model, args), new(reference))
	ref := v.(*reference)
	ref.mu.Lock()
	defer ref.mu.Unlock()
	if ref.text == "" {
		c := startGenerate(t, model, "local", args)
		if got := c.awaitExit(t); got != 0 || strings.Contains(c.stderr.String(), "interrupt") {
			t.Fatalf("undisturbed run exited with %d", got)
		}
		ref.text = c.stdout.String()
	}
	return ref.text
}

func startGenerate(t *testing.T, model, where string, args []string) *command {
	t.Helper()
	return start(t, append([]string{
		"generate", "--device", "cpu", "--prompt", prompt, "--max-tokens", maxTokens,
		"--stages", fmt.Sprintf("%s/0:2@local,%s/2:4@%s", model, model, where),
	}, args...)...)
}

// split is a generation that runs its second half on a node.
type split struct {
	model    string   // default: gpt2
	textArgs []string // for generate, those that change the text
	genArgs  []string // the others
	nodeArgs []string
	spare    string // address of a second node for the stage, if any

	want      string // what the generation has to print
	addr      string
	node, gen *command
}

// run starts the node and the generation, and returns in the middle of the text.
func (s *split) run(t *testing.T) {
	t.Helper()
	if s.model == "" {
		s.model = "gpt2"
	}
	s.want = undisturbed(t, s.model, s.textArgs)
	s.addr = freeAddr(t)
	s.startNode(t)
	where := s.addr
	if s.spare != "" {
		where += "+" + s.spare
	}
	s.gen = startGenerate(t, s.model, where, slices.Concat(s.textArgs, s.genArgs))
	s.gen.stdout.await(t, s.gen.exited, "text", func(text string) bool { return len(text) > len(s.want)/20 })
}

func (s *split) startNode(t *testing.T) {
	t.Helper()
	s.node = startServing(t, s.addr, append([]string{"--serve", s.model + "/2:4"}, s.nodeArgs...)...)
}

// checkRecovered waits for the generation to end. That the summary counts an
// interruption proves that the text was not complete before.
func (s *split) checkRecovered(t *testing.T) {
	t.Helper()
	if got := s.gen.awaitExit(t); got != 0 {
		t.Errorf("generate exited with %d, want 0", got)
	}
	if got := s.gen.stdout.String(); got != s.want {
		t.Errorf("generate printed\n%q, want the text of an undisturbed run\n%q", got, s.want)
	}
	if !strings.Contains(s.gen.stderr.String(), "interruptions recovered from: ") {
		t.Error("the generation was not interrupted")
	}
}

func TestGenerationSurvivesDeadNode(t *testing.T) {
	requireWorker(t)
	tests := []struct {
		name string
		s    split
		key  bool
	}{
		{"same identity", split{}, true},
		{"new identity", split{model: "smollm2"}, false},
		{"temperature", split{textArgs: []string{"--temperature", "1", "--seed", "1"}}, true},
		{"no cache", split{textArgs: []string{"--no-cache", "--max-tokens", "400"}}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &tt.s
			if tt.key {
				s.nodeArgs = []string{"--key", filepath.Join(t.TempDir(), "node.key")}
			}
			s.run(t)
			s.node.kill(t)
			s.gen.awaitLog(t, "retrying")
			s.startNode(t)
			s.checkRecovered(t)
			const warning = "another peer answers at this address"
			if got := strings.Contains(s.gen.stderr.String(), warning); got == tt.key {
				t.Errorf("warned about another peer: %v, want %v", got, !tt.key)
			}
		})
	}
}

func TestGenerationMovesToAnotherNode(t *testing.T) {
	requireWorker(t)
	tests := []struct {
		name string
		s    split
	}{
		{"cache", split{}},
		{"temperature", split{model: "smollm2", textArgs: []string{"--temperature", "1", "--seed", "1"}}},
		{"no cache", split{textArgs: []string{"--no-cache", "--max-tokens", "400"}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &tt.s
			s.spare = freeAddr(t)
			model := cmp.Or(s.model, "gpt2")
			startServing(t, s.spare, "--serve", model+"/2:4")
			s.run(t)
			s.node.kill(t) // and nobody starts it again
			s.checkRecovered(t)
		})
	}
}

// The second address must not keep the generation from going on at the first.
func TestGenerationReturnsToTheFirstNode(t *testing.T) {
	requireWorker(t)
	for _, tt := range []struct {
		name, serve string
		kill        bool
	}{
		{"second is lost too", "gpt2/2:4", true},
		{"second serves another stage", "gpt2/0:2", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &split{spare: freeAddr(t)}
			second := startServing(t, s.spare, "--serve", tt.serve)
			s.run(t)
			if tt.kill {
				second.kill(t)
			}
			s.node.kill(t)
			s.gen.awaitLog(t, "retrying")
			s.startNode(t)
			s.checkRecovered(t)
		})
	}
}

func TestNodeStaysDown(t *testing.T) {
	requireWorker(t)
	for _, tt := range []struct {
		name, second string // what the second node serves, if there is one
		kill         bool
	}{
		{"only node", "", false},
		{"both nodes", "gpt2/2:4", true},
		{"second serves another stage", "gpt2/0:2", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &split{genArgs: []string{"--retry-for", "2s"}}
			var second *command
			if tt.second != "" {
				s.spare = freeAddr(t)
				second = startServing(t, s.spare, "--serve", tt.second)
			}
			s.run(t)
			if tt.kill {
				second.kill(t)
			}
			s.node.kill(t)
			if got := s.gen.awaitExit(t); got != 1 {
				t.Errorf("generate exited with %d, want 1", got)
			}
			s.checkPartial(t)
			log := s.gen.stderr.String()
			last := log[strings.LastIndex(strings.TrimSpace(log), "\n")+1:]
			want := []string{"command failed", "gpt2/2:4", s.addr}
			if tt.kill {
				want = want[:2] // the last try was at either of them
			} else if s.spare != "" {
				want = append(want, s.spare, "not served here")
			}
			for _, part := range want {
				if !strings.Contains(last, part) {
					t.Errorf("last line of the log is %q, want it to mention %q", last, part)
				}
			}
		})
	}
}

// checkPartial checks a generation that ended early.
func (s *split) checkPartial(t *testing.T) {
	t.Helper()
	got := strings.TrimSuffix(s.gen.stdout.String(), "\n")
	if len(got) <= len(s.want)/20 || len(got) >= len(s.want)-1 || !strings.HasPrefix(s.want, got) {
		t.Errorf("generate printed %q, want the first part of %q", got, s.want)
	}
}

func TestNodesFindEachOtherAgain(t *testing.T) {
	requireWorker(t) // for the skip message only: these nodes serve nothing
	t.Parallel()
	addr, key := freeAddr(t), filepath.Join(t.TempDir(), "node.key")
	first := startServing(t, addr, "--key", key)
	other := startServing(t, "127.0.0.1:0", "--peers", addr)
	other.awaitLog(t, "peer connected")
	first.kill(t)
	other.awaitLog(t, "peer disconnected")
	other.awaitLog(t, "peer is unreachable")
	startServing(t, addr, "--key", key).awaitLog(t, "peer connected")
	other.awaitLog(t, "peer is reachable again")
}

func TestGenerationSurvives(t *testing.T) {
	requireWorker(t)
	short := []string{"--stage-timeout", "2s"}
	tests := []struct {
		name  string
		s     split
		hit   func(*testing.T, *split)
		logs  string // by the generation
		nodes string // by the last node
	}{
		{
			name: "dead worker of the node",
			hit: func(t *testing.T, s *split) {
				t.Helper()
				killProcess(t, s.node.worker(t))
			},
			logs: "stage is down", nodes: "worker restarted",
		},
		{
			name: "dead worker of its own",
			s:    split{model: "smollm2"},
			hit: func(t *testing.T, s *split) {
				t.Helper()
				killProcess(t, s.gen.worker(t))
			},
			logs: "worker restarted",
		},
		{
			name: "hung worker of the node",
			s:    split{nodeArgs: short},
			hit: func(t *testing.T, s *split) {
				t.Helper()
				suspend(t, s.node.worker(t))
			},
			logs: "stage is down: python: worker exited: no answer within 2s", nodes: "worker restarted",
		},
		{
			name: "hung worker of its own",
			s:    split{genArgs: short},
			hit: func(t *testing.T, s *split) {
				t.Helper()
				suspend(t, s.gen.worker(t))
			},
			logs: "no answer within 2s",
		},
		{
			name: "slow worker of a patient node",
			s:    split{genArgs: []string{"--stage-timeout", "1s"}},
			hit: func(t *testing.T, s *split) {
				t.Helper()
				pid := s.node.worker(t)
				suspend(t, pid)
				s.gen.awaitLog(t, "retrying")
				resume(t, pid)
			},
			logs: "stage did not answer in time: limit 2s",
		},
		{
			name: "silent node that is replaced",
			hit: func(t *testing.T, s *split) {
				t.Helper()
				suspend(t, s.node.cmd.Process.Pid)
				s.gen.awaitLog(t, "retrying")
				s.node.kill(t)
				s.startNode(t)
			},
			logs: "peer silent", nodes: "peer connected",
		},
		{
			name: "silent node that comes back",
			hit: func(t *testing.T, s *split) {
				t.Helper()
				pid := s.node.cmd.Process.Pid
				suspend(t, pid)
				s.gen.awaitLog(t, "retrying")
				resume(t, pid)
			},
			logs: "peer silent", nodes: "peer connected",
		},
		{
			name: "everything lost at once",
			s:    split{model: "smollm2", textArgs: []string{"--temperature", "1", "--seed", "1"}},
			hit: func(t *testing.T, s *split) {
				t.Helper()
				killProcess(t, s.gen.worker(t))
				s.node.kill(t)
				s.startNode(t)
			},
			logs: "worker restarted", nodes: "peer connected",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &tt.s
			s.run(t)
			tt.hit(t, s)
			s.checkRecovered(t)
			if got := s.gen.stderr.String(); !strings.Contains(got, tt.logs) {
				t.Errorf("generate logged nothing about %q", tt.logs)
			}
			s.node.awaitLog(t, tt.nodes)
		})
	}
}

func TestInterruptDuringRecovery(t *testing.T) {
	requireWorker(t)
	t.Parallel()
	s := &split{}
	s.run(t)
	s.node.kill(t)
	s.gen.awaitLog(t, "retrying")
	interrupted := time.Now()
	interrupt(t, s.gen)
	if got := s.gen.awaitExit(t); got != 0 {
		t.Errorf("generate exited with %d after Ctrl-C, want 0", got)
	}
	if took := time.Since(interrupted); took > 5*time.Second {
		t.Errorf("generate took %v to stop", took)
	}
	s.checkPartial(t)
}
