//go:build unix

package main

import (
	"errors"
	"io"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// interrupt is Ctrl-C.
func interrupt(t *testing.T, c *command) {
	t.Helper()
	if err := c.cmd.Process.Signal(syscall.SIGINT); err != nil && !errors.Is(err, os.ErrProcessDone) {
		t.Fatal(err)
	}
}

// descendants is the reading end of a pipe that every process inherits.
type descendants struct{ r *os.File }

func startTracked(t *testing.T, cmd *exec.Cmd) descendants {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	cmd.ExtraFiles = []*os.File{w}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	_ = w.Close() // ours; the others end with their processes
	return descendants{r}
}

// awaitAllGone fails the test unless all processes exit.
func (d descendants) awaitAllGone(t *testing.T) {
	t.Helper()
	defer func() { _ = d.r.Close() }() // nothing to lose: it was only read
	if err := d.r.SetReadDeadline(time.Now().Add(patience)); err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(d.r); err != nil {
		t.Errorf("a process that shardwave started is still running: %v", err)
	}
}

type process struct {
	pid, parent int
	command     string
}

func processes(t *testing.T) []process {
	t.Helper()
	out, err := exec.CommandContext(t.Context(), "ps", "-axww", "-o", "pid=,ppid=,command=").Output()
	if err != nil {
		t.Fatal(err)
	}
	var ps []process
	for line := range strings.Lines(string(out)) {
		fields := strings.Fields(line)
		pid, err1 := strconv.Atoi(fields[0])
		parent, err2 := strconv.Atoi(fields[1])
		if err := errors.Join(err1, err2); err != nil {
			t.Fatal(err)
		}
		ps = append(ps, process{pid, parent, strings.Join(fields[2:], " ")})
	}
	return ps
}

// worker returns the pid of the Python process of c, whose parent is uv.
func (c *command) worker(t *testing.T) int {
	t.Helper()
	all := processes(t)
	for _, uv := range all {
		if uv.parent != c.cmd.Process.Pid {
			continue
		}
		i := slices.IndexFunc(all, func(p process) bool {
			return p.parent == uv.pid && strings.Contains(p.command, "shardwave_worker")
		})
		if i >= 0 {
			return all[i].pid
		}
	}
	t.Fatalf("shardwave (pid %d) has no worker", c.cmd.Process.Pid)
	return 0
}

// suspend stops a process, which leaves its connections open, until the test
// ends or something resumes or kills it.
func suspend(t *testing.T, pid int) {
	t.Helper()
	if err := syscall.Kill(pid, syscall.SIGSTOP); err != nil {
		t.Fatalf("suspend %d: %v", pid, err)
	}
	t.Cleanup(func() {
		_ = syscall.Kill(pid, syscall.SIGCONT) // it is gone unless the test failed
	})
}

func resume(t *testing.T, pid int) {
	t.Helper()
	if err := syscall.Kill(pid, syscall.SIGCONT); err != nil {
		t.Fatalf("resume %d: %v", pid, err)
	}
}
