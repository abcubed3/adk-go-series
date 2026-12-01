package main

import (
	"context"
	"errors"
	"fmt"
	"log"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
)

func main() {
	ctx := context.Background()

	// 1. Classic parallel + sequential pipeline.
	classicAg, err := NewClassicReviewPipeline(
		mockllm.New("mock-sec", mockllm.TextTurn("Security OK: least-privilege IAM.")),
		mockllm.New("mock-lat", mockllm.TextTurn("Latency OK: P99 12ms.")),
		mockllm.New("mock-synth", mockllm.TextTurn("VERDICT: Ship v2.8.0 release.")),
	)
	if err != nil {
		log.Fatalf("NewClassicReviewPipeline: %v", err)
	}
	classicOut, _, _, err := RunSingleTurn(ctx, classicAg, "alice", "s-classic", "Review PR #412")
	if err != nil {
		log.Fatalf("classic run: %v", err)
	}
	fmt.Println("1) Classic Parallel+Sequential:", classicOut)

	// 2. Classic loopagent with exitlooptool.
	loopAg, err := NewIterativeRefinementLoop(
		mockllm.New("mock-drafter",
			mockllm.TextTurn("Draft v1: bumped dependency."),
			mockllm.TextTurn("Draft v2: bumped ADK v2.8.0 and added rollback note."),
		),
		mockllm.New("mock-critic",
			mockllm.TextTurn("Add rollback instructions."),
			mockllm.ToolCallTurn("exit_loop", map[string]any{}),
		),
		4,
	)
	if err != nil {
		log.Fatalf("NewIterativeRefinementLoop: %v", err)
	}
	_, _, loopState, err := RunSingleTurn(ctx, loopAg, "alice", "s-loop", "Draft release notes")
	if err != nil {
		log.Fatalf("loop run: %v", err)
	}
	draft, _ := loopState.Get("draft_notes")
	fmt.Println("2) LoopAgent (early exit_loop):", draft)

	// 3. v2 Graph workflow (JoinNode + conditional routing + RetryConfig).
	errTransient := errors.New("transient backend timeout")
	graphAg, err := NewReleaseGateGraph(
		mockllm.New("mock-cost", mockllm.TextTurn("+$4/month")),
		mockllm.New("mock-deep", mockllm.TextTurn("Deep review passed after retry.")),
		errTransient,
	)
	if err != nil {
		log.Fatalf("NewReleaseGateGraph: %v", err)
	}
	graphOut, _, _, err := RunSingleTurn(ctx, graphAg, "alice", "s-graph", "iam-change")
	if err != nil {
		log.Fatalf("graph run: %v", err)
	}
	fmt.Println("3) Graph Workflow (JoinNode + Route + Retry):", graphOut)

	// 4. DynamicNode + RunNode + ParallelWorker + ModeTask OutputKey.
	dynAg, err := NewDynamicOrchestratorAgent(
		mockllm.New("mock-item",
			mockllm.TextTurn("shard-ok-1"),
			mockllm.TextTurn("shard-ok-2"),
		),
		mockllm.New("mock-task",
			mockllm.ToolCallTurn("finish_task", map[string]any{"result": "all shards verified"}),
		),
	)
	if err != nil {
		log.Fatalf("NewDynamicOrchestratorAgent: %v", err)
	}
	_, _, dynState, err := RunSingleTurn(ctx, dynAg, "alice", "s-dyn", "run dynamic")
	if err != nil {
		log.Fatalf("dynamic run: %v", err)
	}
	taskSummary, _ := dynState.Get("task_summary")
	fmt.Println("4) DynamicNode + ModeTask OutputKey:", taskSummary)

	// 5. AgentTool vs SubAgents transfer.
	toolCoord, err := NewAgentToolCoordinator(
		mockllm.New("mock-coord",
			mockllm.ToolCallTurn("slo_estimator", map[string]any{"request": "canary 10%"}),
			mockllm.TextTurn("Proceed with canary: slo_estimator returned tier=low."),
		),
		mockllm.New("mock-est",
			mockllm.ToolCallTurn("set_model_response", map[string]any{
				"tier":      "low",
				"rationale": "canary limited to 10% traffic",
			}),
		),
	)
	if err != nil {
		log.Fatalf("NewAgentToolCoordinator: %v", err)
	}
	coordOut, _, _, err := RunSingleTurn(ctx, toolCoord, "alice", "s-agenttool", "Check canary risk")
	if err != nil {
		log.Fatalf("agenttool run: %v", err)
	}
	fmt.Println("5) AgentTool Coordinator:", coordOut)
}
