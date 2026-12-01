package main

import (
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"golang.org/x/sync/errgroup"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// ScanFinding captures typed output from a graph node.
type ScanFinding struct {
	Score   int    `json:"score"`
	Summary string `json:"summary"`
}

// NewReleaseGateGraph constructs a v2 graph-backed agent via workflowagent.New.
// Topology:
//
//	Start -> (sec_scan, cost_scan) -> JoinNode("gate_join") -> risk_router
//	risk_router --["fast"]--> auto_approve
//	risk_router --[Default]--> deep_reviewer (AgentNode with RetryConfig)
func NewReleaseGateGraph(costLLM, deepReviewerLLM model.LLM, transientErr error) (agent.Agent, error) {
	secScan := workflow.NewFunctionNode("sec_scan",
		func(_ agent.Context, input any) (ScanFinding, error) {
			text := fmt.Sprint(input)
			if len(text) > 0 && text != "low-risk" {
				return ScanFinding{Score: 80, Summary: "IAM policy diff detected"}, nil
			}
			return ScanFinding{Score: 10, Summary: "No privilege changes"}, nil
		},
		workflow.NodeConfig{Timeout: 2 * time.Second},
	)

	costAgent, err := llmagent.New(llmagent.Config{
		Name:        "cost_scan",
		Description: "Estimates Cloud Run & Spanner cost impact.",
		Model:       costLLM,
		Instruction: "Return a concise cost impact note for this release.",
		// ModeUnset defaults to ModeSingleTurn when wrapped in workflow.NewAgentNode.
	})
	if err != nil {
		return nil, fmt.Errorf("cost_scan agent: %w", err)
	}
	costNode, err := workflow.NewAgentNode(costAgent, workflow.NodeConfig{
		Timeout: 2 * time.Second,
	})
	if err != nil {
		return nil, fmt.Errorf("cost_scan node: %w", err)
	}

	// JoinNode is an unconditional fan-in barrier receiving map[string]any
	// keyed by predecessor node name ("sec_scan", "cost_scan").
	gateJoin := workflow.NewJoinNode("gate_join")

	// NewFunctionNode returning *session.Event lets a router set both
	// ev.Routes and ev.Output on the same terminal event.
	riskRouter := workflow.NewFunctionNode("risk_router",
		func(ctx agent.Context, joined map[string]any) (*session.Event, error) {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			route := "deep"
			if rawSec, ok := joined["sec_scan"]; ok {
				if f, ok := rawSec.(ScanFinding); ok && f.Score < 30 {
					route = "fast"
				}
			}
			ev.Routes = []string{route}
			ev.Output = fmt.Sprintf("routed=%s cost=%v", route, joined["cost_scan"])
			return ev, nil
		},
		workflow.NodeConfig{},
	)

	autoApprove := workflow.NewFunctionNode("auto_approve",
		func(ctx agent.Context, summary string) (*session.Event, error) {
			msg := "AUTO_APPROVED: " + summary
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Output = msg
			ev.Content = &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{{Text: msg}},
			}
			return ev, nil
		},
		workflow.NodeConfig{},
	)

	// Demonstrate RetryConfig on an AgentNode (or downstream node).
	var attempts atomic.Int32
	deepAgent, err := llmagent.New(llmagent.Config{
		Name:        "deep_reviewer",
		Description: "Performs deep architecture review on high-risk diffs.",
		Model:       deepReviewerLLM,
		Instruction: "Perform a deep production readiness review.",
		OutputKey:   "deep_review_report",
	})
	if err != nil {
		return nil, fmt.Errorf("deep_reviewer agent: %w", err)
	}
	deepInnerNode, err := workflow.NewAgentNode(deepAgent, workflow.NodeConfig{})
	if err != nil {
		return nil, fmt.Errorf("deep_reviewer node: %w", err)
	}

	// Wrap deepInnerNode in a DynamicNode with RetryConfig to exercise
	// exponential backoff recovery on transient errors.
	deepWrapper := workflow.NewDynamicNode("deep_reviewer_with_retry",
		func(ctx agent.Context, in string, _ func(*session.Event) error) (string, error) {
			if transientErr != nil && attempts.Add(1) == 1 {
				return "", transientErr
			}
			return workflow.RunNode[string](ctx, deepInnerNode, in, workflow.WithUseAsOutput())
		},
		workflow.NodeConfig{
			RetryConfig: &workflow.RetryConfig{
				MaxAttempts:   3,
				InitialDelay:  time.Millisecond,
				MaxDelay:      5 * time.Millisecond,
				BackoffFactor: 2.0,
				Jitter:        0.1,
				ShouldRetry: func(err error) bool {
					return transientErr != nil && errors.Is(err, transientErr)
				},
			},
		},
	)

	edges := workflow.NewEdgeBuilder().
		AddFanOut(workflow.Start, secScan, costNode).
		AddFanIn(gateJoin, secScan, costNode).
		Add(gateJoin, riskRouter).
		AddRoute(riskRouter, autoApprove, workflow.StringRoute("fast")).
		AddRoute(riskRouter, deepWrapper, workflow.Default).
		Build()

	return workflowagent.New(workflowagent.Config{
		Name:        "release_gate_graph",
		Description: "Graph workflow with fan-out/JoinNode, conditional routing, and node retries.",
		SubAgents:   []agent.Agent{costAgent, deepAgent},
		Edges:       edges,
	})
}

// NewDynamicOrchestratorAgent demonstrates Go-native imperative orchestration
// via workflow.NewDynamicNode + workflow.RunNode (both concurrent fan-out with
// WithUseSubBranch and dispatching a ModeTask agent so OutputKey is written)
// alongside workflow.NewParallelWorker.
func NewDynamicOrchestratorAgent(itemLLM, taskLLM model.LLM) (agent.Agent, error) {
	itemAgent, err := llmagent.New(llmagent.Config{
		Name:        "shard_analyzer",
		Description: "Analyzes one service shard.",
		Model:       itemLLM,
		Instruction: "Analyze the shard payload concisely.",
	})
	if err != nil {
		return nil, fmt.Errorf("shard_analyzer: %w", err)
	}
	itemNode, err := workflow.NewAgentNode(itemAgent, workflow.NodeConfig{})
	if err != nil {
		return nil, fmt.Errorf("shard_analyzer node: %w", err)
	}

	parallelBatch, err := workflow.NewParallelWorker("batch_analyzer", itemNode, 2, workflow.NodeConfig{})
	if err != nil {
		return nil, fmt.Errorf("batch_analyzer: %w", err)
	}

	// ModeTask agent dispatched via workflow.RunNode from a DynamicNode writes
	// finish_task's result to OutputKey ("task_summary").
	taskAgent, err := llmagent.New(llmagent.Config{
		Name:        "task_summarizer",
		Description: "Finalizes dynamic orchestration report via finish_task.",
		Model:       taskLLM,
		Mode:        llmagent.ModeTask,
		Instruction: "Call finish_task with the consolidated summary.",
		OutputKey:   "task_summary",
	})
	if err != nil {
		return nil, fmt.Errorf("task_summarizer: %w", err)
	}
	taskNode, err := workflow.NewAgentNode(taskAgent, workflow.NodeConfig{})
	if err != nil {
		return nil, fmt.Errorf("task_summarizer node: %w", err)
	}

	subCheck := workflow.NewFunctionNode("sub_check",
		func(_ agent.Context, shard string) (string, error) {
			return "ok:" + shard, nil
		},
		workflow.NodeConfig{},
	)

	orchestrator := workflow.NewDynamicNode("dynamic_orchestrator",
		func(ctx agent.Context, _ string, _ func(*session.Event) error) (string, error) {
			// 1. Run parallel worker over a slice of shards with bounded concurrency=2.
			batchOut, err := workflow.RunNode[[]any](ctx, parallelBatch, []string{"auth", "billing"})
			if err != nil {
				return "", fmt.Errorf("parallelBatch: %w", err)
			}

			// 2. Concurrent RunNode calls with isolated sub-branches and stable RunIDs.
			results := make([]string, 2)
			g, gCtx := errgroup.WithContext(ctx)
			agCtx := ctx.WithAgentContext(gCtx)
			for i, shard := range []string{"eu", "us"} {
				g.Go(func() error {
					out, err := workflow.RunNode[string](agCtx, subCheck, shard,
						workflow.WithUseSubBranch(),
						workflow.WithRunID("region-"+shard),
					)
					if err != nil {
						return err
					}
					results[i] = out
					return nil
				})
			}
			if err := g.Wait(); err != nil {
				return "", err
			}

			// 3. Dispatch a ModeTask agent via RunNode so runTask captures OutputKey.
			summaryInput := fmt.Sprintf("batch=%v regions=%v", batchOut, results)
			taskOut, err := workflow.RunNode[any](ctx, taskNode, summaryInput)
			if err != nil {
				return "", fmt.Errorf("taskNode: %w", err)
			}
			return fmt.Sprintf("batch=%v regions=%v task=%v", batchOut, results, taskOut), nil
		},
		workflow.NodeConfig{},
	)

	return workflowagent.New(workflowagent.Config{
		Name:        "dynamic_orchestrator_wf",
		Description: "Imperative DynamicNode + RunNode + ParallelWorker + ModeTask dispatch.",
		SubAgents:   []agent.Agent{itemAgent, taskAgent},
		Edges:       workflow.Chain(workflow.Start, orchestrator),
	})
}
