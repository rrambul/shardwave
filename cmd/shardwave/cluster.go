package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"slices"
	"strconv"
	"strings"

	"github.com/rrambul/shardwave/internal/executor"
	"github.com/rrambul/shardwave/internal/executor/python"
	"github.com/rrambul/shardwave/internal/node"
	"github.com/rrambul/shardwave/internal/pipeline"
	"github.com/rrambul/shardwave/internal/transport/tcp"
)

const (
	local       = "local"
	stagesUsage = "comma-separated stages in order, each model/first:end@local or @host:port;\n" +
		"generate also takes several nodes that serve the stage, @host1:port+host2:port, and moves on to the next when one fails"
)

// placement is a stage and where it runs: local, or the address of a node or of
// several, joined by "+".
type placement struct {
	stage executor.StageID
	where string
}

func (p placement) addrs() []string { return strings.Split(p.where, "+") }

func parsePlacements(s string) ([]placement, error) {
	var ps []placement
	for _, item := range splitList(s) {
		stage, where, ok := strings.Cut(item, "@")
		if !ok || stage == "" || where == "" {
			return nil, fmt.Errorf("stage %q does not look like gpt2/0:6@local or gpt2/6:12@host:port", item)
		}
		p := placement{stage: executor.StageID(stage), where: where}
		if err := checkAddrs(p.addrs()); err != nil {
			return nil, fmt.Errorf("stage %q: %w", item, err)
		}
		ps = append(ps, p)
	}
	if len(ps) == 0 {
		return nil, errors.New("--stages is required")
	}
	ids := make([]executor.StageID, len(ps))
	for i, p := range ps {
		ids[i] = p.stage
	}
	return ps, pipeline.Check(ids)
}

func checkAddrs(addrs []string) error {
	for i, addr := range addrs {
		switch {
		case addr == "":
			return errors.New("an address next to a + is missing")
		case addr == local && len(addrs) > 1:
			return errors.New("local cannot be combined with other addresses")
		case slices.Contains(addrs[:i], addr):
			return fmt.Errorf("address %s is there twice", addr)
		}
		if addr != local {
			if err := checkAddr(addr); err != nil {
				return err
			}
		}
	}
	return nil
}

func checkAddr(addr string) error {
	_, port, err := net.SplitHostPort(addr)
	if err != nil {
		return fmt.Errorf("address %q must be in host:port form", addr)
	}
	n, err := strconv.ParseUint(port, 10, 16)
	if err != nil || n == 0 {
		return fmt.Errorf("address %q needs a port from 1 to 65535", addr)
	}
	return nil
}

// cluster is a node that serves nobody and runs pipelines on its own workers
// and on other nodes.
type cluster struct {
	node  *node.Node
	log   *slog.Logger
	stop  context.CancelFunc
	done  chan error
	local *workers
}

func openCluster(ctx context.Context, key string, log *slog.Logger) (*cluster, error) {
	id, err := loadIdentity(key)
	if err != nil {
		return nil, err
	}
	// Detached from ctx, so that sessions on other nodes can still be released
	// after Ctrl-C.
	ctx, stop := context.WithCancel(context.WithoutCancel(ctx))
	c := &cluster{
		node: node.New(node.Config{ID: id.ID(), Transport: tcp.New(id, tcp.Options{}), Logger: log}),
		log:  log,
		stop: stop,
		done: make(chan error, 1),
	}
	go func() { c.done <- c.node.Run(ctx) }()
	return c, nil
}

// pipelines connects to the nodes and starts the workers that plans need, and
// returns one pipeline per plan. It fails if any of them cannot be had now, but
// of several nodes for a stage, one is enough. A node that is not connected is
// dialled again when it is needed. Call it once.
func (c *cluster) pipelines(ctx context.Context, cfg python.Config, plans ...[]placement) ([]*pipeline.Pipeline, error) {
	dialled := map[string]error{} // what came of it, by address
	var here []executor.StageID
	for _, plan := range plans {
		for _, p := range plan {
			if p.where == local {
				here = append(here, p.stage)
				continue
			}
			for _, addr := range p.addrs() {
				if _, ok := dialled[addr]; !ok {
					_, dialled[addr] = c.node.Connect(ctx, addr)
				}
			}
			if _, err := firstUp(p.addrs(), dialled); err != nil {
				return nil, err
			}
		}
	}
	for _, err := range dialled {
		if err != nil {
			c.log.Warn("node does not answer, starting without it", "err", err)
		}
	}
	w, err := startWorkers(ctx, here, cfg, c.log)
	if err != nil {
		return nil, err
	}
	c.local = w

	ps := make([]*pipeline.Pipeline, len(plans))
	for i, plan := range plans {
		stages := make([]pipeline.Stage, len(plan))
		for j, p := range plan {
			stages[j] = pipeline.Stage{ID: p.stage, Executor: c.executor(p, dialled)}
		}
		if ps[i], err = pipeline.New(stages); err != nil {
			return nil, err
		}
	}
	return ps, nil
}

// executor returns what runs p, once its nodes were dialled.
func (c *cluster) executor(p placement, dialled map[string]error) executor.Executor {
	addrs := p.addrs()
	switch {
	case p.where == local:
		return c.local
	case len(addrs) == 1:
		return c.node.At(p.where)
	}
	nodes := make([]executor.Executor, len(addrs))
	for i, addr := range addrs {
		nodes[i] = c.node.At(addr)
	}
	first, _ := firstUp(addrs, dialled) // one is up, or pipelines had failed
	return newFailover(nodes, first, c.log)
}

// firstUp returns the index of the first address that answered.
func firstUp(addrs []string, dialled map[string]error) (int, error) {
	var errs error
	for i, addr := range addrs {
		if dialled[addr] == nil {
			return i, nil
		}
		errs = errors.Join(errs, dialled[addr])
	}
	return 0, errs
}

// close stops the workers and leaves the mesh.
func (c *cluster) close() error {
	var err error
	if c.local != nil {
		err = c.local.Close()
	}
	c.stop()
	return errors.Join(err, <-c.done)
}
