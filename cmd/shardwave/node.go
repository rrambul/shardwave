package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rrambul/shardwave/internal/discovery/mdns"
	"github.com/rrambul/shardwave/internal/discovery/static"
	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/executor/python"
	"github.com/rrambul/shardwave/internal/node"
	"github.com/rrambul/shardwave/internal/peer"
	"github.com/rrambul/shardwave/internal/pipeline"
	"github.com/rrambul/shardwave/internal/transport"
	"github.com/rrambul/shardwave/internal/transport/tcp"
)

const (
	keyUsage    = "file holding this node's private key, created if missing (default: a new key each run)"
	deviceUsage = "where local stages run: auto, cpu, mps or cuda"
	dtypeUsage  = "type of the weights and the KV cache of local stages: f32, or bf16 for half the memory"

	defaultStageTimeout   = time.Minute
	defaultRestartTimeout = time.Minute
	restartTimeoutUsage   = "how long a restarted local worker may take to load its layers"
)

func runNode(ctx context.Context, args []string, _, stderr io.Writer, log *slog.Logger) (err error) {
	fs := newFlags("node", stderr)
	listen := fs.String("listen", "127.0.0.1:7000", "address to accept peers on")
	peers := fs.String("peers", "", "comma-separated addresses to connect to")
	findPeers := fs.Bool("mdns", false, "announce this node on the local network and connect to the nodes found there")
	key := fs.String("key", "", keyUsage)
	serve := fs.String("serve", "", "comma-separated stages to serve, such as gpt2/0:6")
	device := fs.String("device", "auto", deviceUsage)
	dtype := fs.String("dtype", "f32", dtypeUsage)
	stageTimeout := fs.Duration("stage-timeout", defaultStageTimeout, "how long a worker may take for a request before it is restarted")
	restartTimeout := fs.Duration("restart-timeout", defaultRestartTimeout, restartTimeoutUsage)
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if err := checkTimeout("--stage-timeout", *stageTimeout); err != nil {
		return usageError(fs, err)
	}
	if err := checkTimeout("--restart-timeout", *restartTimeout); err != nil {
		return usageError(fs, err)
	}
	if err := checkDevice(*device); err != nil {
		return usageError(fs, err)
	}
	if err := checkDType(*dtype); err != nil {
		return usageError(fs, err)
	}
	peerAddrs := splitList(*peers)
	for _, addr := range peerAddrs {
		if err := checkAddr(addr); err != nil {
			return usageError(fs, fmt.Errorf("--peers: %w", err))
		}
	}
	if _, err := net.ResolveTCPAddr("tcp", *listen); err != nil {
		return usageError(fs, fmt.Errorf("--listen: %w", err))
	}
	if *findPeers {
		if err := checkReachable(*listen); err != nil {
			return usageError(fs, err)
		}
	}
	ids := splitList(*serve)
	stages := make([]executor.StageID, len(ids))
	for i, s := range ids {
		stages[i] = executor.StageID(s)
		if _, _, _, err := pipeline.ParseStage(stages[i]); err != nil {
			return usageError(fs, fmt.Errorf("--serve: %w", err))
		}
	}
	id, err := loadIdentity(*key)
	if err != nil {
		return err
	}

	cfg := node.Config{
		ID:        id.ID(),
		Discovery: []transport.Discovery{static.New(peerAddrs...)},
		Logger:    log,
	}
	if len(stages) > 0 {
		log.Info("loading stages", "stages", *serve)
		var w *workers // not :=, which would hide the err that the defer sets
		w, err = startWorkers(ctx, stages, python.Config{
			Device:         *device,
			DType:          *dtype,
			Stderr:         stderr,
			RequestTimeout: *stageTimeout,
			RestartTimeout: *restartTimeout,
		}, log)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, w.Close()) }()
		cfg.Local = w
	}
	tr := tcp.New(id, tcp.Options{})
	if err := tr.Listen(ctx, *listen); err != nil {
		return errors.Join(err, tr.Close())
	}
	log.Info("listening", "node", id.ID().Short(), "addr", tr.Addr().String())
	cfg.Transport = tr
	if *findPeers {
		responder, err := mdns.Announce(ctx, id.ID(), tr.Addr().(*net.TCPAddr).AddrPort())
		if err != nil {
			return errors.Join(err, tr.Close())
		}
		defer responder.Close()
		cfg.Discovery = append(cfg.Discovery, mdns.New(id.ID()))
	}
	return node.New(cfg).Run(ctx)
}

// checkReachable refuses an address that is no use to announce with mDNS.
func checkReachable(listen string) error {
	addr, err := net.ResolveTCPAddr("tcp", listen)
	if err != nil {
		return fmt.Errorf("--listen: %w", err)
	}
	if ip := addr.IP; ip == nil || ip.IsUnspecified() || ip.To4() != nil && !ip.IsLoopback() {
		return nil
	}
	return fmt.Errorf("--mdns needs an IPv4 address in --listen that other machines can reach, such as 0.0.0.0:%d, not %s", addr.Port, listen)
}

func checkTimeout(flag string, d time.Duration) error {
	if d <= 0 {
		return fmt.Errorf("%s is %v, want more than 0", flag, d)
	}
	return nil
}

func checkDevice(s string) error {
	switch s {
	case "auto", "cpu", "mps", "cuda":
		return nil
	}
	return fmt.Errorf("--device is %q, want auto, cpu, mps or cuda", s)
}

func checkDType(s string) error {
	switch s {
	case "f32", "bf16":
		return nil
	}
	return fmt.Errorf("--dtype is %q, want f32 or bf16", s)
}

func splitList(s string) []string {
	return strings.FieldsFunc(s, func(r rune) bool { return r == ',' || r == ' ' })
}

func loadIdentity(path string) (*peer.Identity, error) {
	if path == "" {
		return peer.Generate()
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, fmt.Errorf("create key directory: %w", err)
	}
	return peer.LoadOrGenerate(path)
}
