package main

import (
	"errors"
	"fmt"
	"os/exec"
	"slices"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Called directly: the wrappers of package windows take the address of a struct
// as a plain number, which does not keep the struct in place.
var (
	kernel32                  = windows.NewLazySystemDLL("kernel32.dll")
	queryInformationJobObject = kernel32.NewProc("QueryInformationJobObject")
	setInformationJobObject   = kernel32.NewProc("SetInformationJobObject")

	ntdll            = windows.NewLazySystemDLL("ntdll.dll")
	ntSuspendProcess = ntdll.NewProc("NtSuspendProcess")
	ntResumeProcess  = ntdll.NewProc("NtResumeProcess")
)

// interrupt is Ctrl-Break, which Go reports as os.Interrupt, like Ctrl-C.
// Windows can send only this one to a single process group.
func interrupt(t *testing.T, c *command) {
	t.Helper()
	pid := c.cmd.Process.Pid
	err := windows.GenerateConsoleCtrlEvent(windows.CTRL_BREAK_EVENT, uint32(pid)) //nolint:gosec // a pid is a DWORD
	if err == nil {
		return
	}
	select {
	case <-c.exited:
	case <-time.After(time.Second):
		t.Errorf("send Ctrl-Break to %d: %v; this needs a console", pid, err)
		_ = c.cmd.Process.Kill() // or the test waits for it in vain
	}
}

// descendants is a job: every process that a member starts joins it, too.
type descendants struct{ job windows.Handle }

// startTracked starts cmd in a process group of its own, for interrupt.
func startTracked(t *testing.T, cmd *exec.Cmd) descendants {
	t.Helper()
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Ends what is left when the job is closed, also if that is because the
	// tests were aborted.
	var limits windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION
	limits.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	ok, _, err := setInformationJobObject.Call(uintptr(job), windows.JobObjectExtendedLimitInformation,
		uintptr(unsafe.Pointer(&limits)), unsafe.Sizeof(limits)) //nolint:gosec // how Windows takes a struct
	if ok == 0 {
		t.Fatal(err)
	}
	// Suspended, so that it starts nothing before it is in the job.
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: windows.CREATE_NEW_PROCESS_GROUP | windows.CREATE_SUSPENDED}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	err = withProcess(cmd.Process.Pid, windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, func(p windows.Handle) error {
		return windows.AssignProcessToJobObject(job, p)
	})
	if err == nil {
		err = callOnProcess(ntResumeProcess, cmd.Process.Pid)
	}
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait() // it was killed
		t.Fatal(err)
	}
	return descendants{job}
}

// awaitAllGone fails the test unless all processes exit.
func (d descendants) awaitAllGone(t *testing.T) {
	t.Helper()
	defer func() { _ = windows.CloseHandle(d.job) }() // kills what is left
	for end := time.Now().Add(patience); ; time.Sleep(20 * time.Millisecond) {
		left := d.pids(t)
		if len(left) == 0 {
			return
		}
		if time.Now().After(end) {
			t.Errorf("processes that shardwave started are still running: %v", left)
			return
		}
	}
}

// pids returns the processes that are running.
func (d descendants) pids(t *testing.T) []uintptr {
	t.Helper()
	var list struct { // JOBOBJECT_BASIC_PROCESS_ID_LIST
		assigned, listed uint32
		pids             [64]uintptr
	}
	ok, _, err := queryInformationJobObject.Call(uintptr(d.job), windows.JobObjectBasicProcessIdList,
		uintptr(unsafe.Pointer(&list)), unsafe.Sizeof(list), 0) //nolint:gosec // how Windows returns a struct
	if ok == 0 {
		t.Fatal(err)
	}
	return slices.Clone(list.pids[:list.listed])
}

// worker returns the pid of the Python process of c: the innermost one, because
// the python.exe of a virtual environment only starts the real one.
func (c *command) worker(t *testing.T) int {
	t.Helper()
	ours := c.descendants.pids(t)
	snapshot, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = windows.CloseHandle(snapshot) }() // it was only read
	var python, parents []uint32
	entry := windows.ProcessEntry32{Size: uint32(unsafe.Sizeof(windows.ProcessEntry32{}))}
	for err = windows.Process32First(snapshot, &entry); err == nil; err = windows.Process32Next(snapshot, &entry) {
		if slices.Contains(ours, uintptr(entry.ProcessID)) && windows.UTF16ToString(entry.ExeFile[:]) == "python.exe" {
			python = append(python, entry.ProcessID)
			parents = append(parents, entry.ParentProcessID)
		}
	}
	if !errors.Is(err, windows.ERROR_NO_MORE_FILES) {
		t.Fatal(err)
	}
	innermost := slices.DeleteFunc(python, func(pid uint32) bool { return slices.Contains(parents, pid) })
	if len(innermost) != 1 {
		t.Fatalf("shardwave (pid %d) has the workers %v, want one", c.cmd.Process.Pid, innermost)
	}
	return int(innermost[0])
}

// suspend stops a process, which leaves its connections open, until the test
// ends or something resumes or kills it.
func suspend(t *testing.T, pid int) {
	t.Helper()
	if err := callOnProcess(ntSuspendProcess, pid); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = callOnProcess(ntResumeProcess, pid) // it is gone unless the test failed
	})
}

func resume(t *testing.T, pid int) {
	t.Helper()
	if err := callOnProcess(ntResumeProcess, pid); err != nil {
		t.Fatal(err)
	}
}

func withProcess(pid int, access uint32, do func(windows.Handle) error) error {
	p, err := windows.OpenProcess(access, false, uint32(pid)) //nolint:gosec // a pid is a DWORD
	if err != nil {
		return fmt.Errorf("open process %d: %w", pid, err)
	}
	defer func() { _ = windows.CloseHandle(p) }() // nothing was written
	return do(p)
}

func callOnProcess(proc *windows.LazyProc, pid int) error {
	return withProcess(pid, windows.PROCESS_SUSPEND_RESUME, func(p windows.Handle) error {
		if status, _, _ := proc.Call(uintptr(p)); status != 0 {
			return fmt.Errorf("%s of process %d: status %#x", proc.Name, pid, status)
		}
		return nil
	})
}
