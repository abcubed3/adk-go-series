package main

import (
	"errors"
	"strings"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/workflow"
)

func TestClassicParallelSequentialAndLoop(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	pipe, err := NewClassicReviewPipeline(
		mockllm.New("mock-sec", mockllm.TextTurn("Security clean")),
		mockllm.New("mock-lat", mockllm.TextTurn("Latency 8ms P99")),
		mockllm.New("mock-synth", mockllm.TextTurn("Approved: Security clean & Latency 8ms P99")),
	)
	if err != nil {
		t.Fatalf("NewClassicReviewPipeline: %v", err)
	}

	out, _, state, err := RunSingleTurn(ctx, pipe, "alice", "s-classic", "Review release")
	if err != nil {
		t.Fatalf("RunSingleTurn(pipe): %v", err)
	}
	if !strings.Contains(out, "Approved:") {
		t.Errorf("unexpected pipeline output: %q", out)
	}
	for _, key := range []string{"security_notes", "latency_notes", "release_verdict"} {
		if _, err := state.Get(key); err != nil {
			t.Errorf("expected state[%q] to be populated: %v", key, err)
		}
	}

	// LoopAgent with MaxIterations=5 must stop after iteration 2 when critic calls exit_loop.
	drafterLLM := mockllm.New("mock-drafter",
		mockllm.TextTurn("Draft v1"),
		mockllm.TextTurn("Draft v2 with rollback"),
		mockllm.TextTurn("Draft v3 (should never run)"),
	)
	criticLLM := mockllm.New("mock-critic",
		mockllm.TextTurn("Needs rollback note"),
		mockllm.ToolCallTurn("exit_loop", map[string]any{}),
		mockllm.TextTurn("Should never run"),
	)
	loopAg, err := NewIterativeRefinementLoop(drafterLLM, criticLLM, 5)
	if err != nil {
		t.Fatalf("NewIterativeRefinementLoop: %v", err)
	}
	_, events, loopState, err := RunSingleTurn(ctx, loopAg, "alice", "s-loop", "Write notes")
	if err != nil {
		t.Fatalf("RunSingleTurn(loop): %v", err)
	}
	if drafterLLM.CallCount() != 2 || criticLLM.CallCount() != 2 {
		t.Errorf("expected early loop exit after 2 iterations, got drafter=%d critic=%d",
			drafterLLM.CallCount(), criticLLM.CallCount())
	}
	var escalated bool
	for _, ev := range events {
		if ev.Actions.Escalate {
			escalated = true
			break
		}
	}
	if !escalated {
		t.Errorf("expected exit_loop to emit an event with Actions.Escalate=true")
	}
	if v, err := loopState.Get("draft_notes"); err != nil || v != "Draft v2 with rollback" {
		t.Errorf("draft_notes = (%v, %v), want %q", v, err, "Draft v2 with rollback")
	}
}

func TestGraphWorkflowRoutingJoinAndRetry(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	// Branch A: low-risk routes to auto_approve without invoking deep_reviewer.
	fastDeepLLM := mockllm.New("mock-deep")
	fastGraph, err := NewReleaseGateGraph(
		mockllm.New("mock-cost", mockllm.TextTurn("+$0/mo")),
		fastDeepLLM,
		nil,
	)
	if err != nil {
		t.Fatalf("NewReleaseGateGraph(fast): %v", err)
	}
	fastOut, _, _, err := RunSingleTurn(ctx, fastGraph, "alice", "s-fast", "low-risk")
	if err != nil {
		t.Fatalf("RunSingleTurn(fast): %v", err)
	}
	if !strings.Contains(fastOut, "AUTO_APPROVED:") || !strings.Contains(fastOut, "+$0/mo") {
		t.Errorf("unexpected fast-path output: %q", fastOut)
	}
	if fastDeepLLM.CallCount() != 0 {
		t.Errorf("expected deep_reviewer to be skipped on fast path, got %d calls", fastDeepLLM.CallCount())
	}

	// Branch B: high-risk routes to deep_reviewer, fails once with transientErr, retries and succeeds.
	errTransient := errors.New("upstream 503")
	deepGraph, err := NewReleaseGateGraph(
		mockllm.New("mock-cost", mockllm.TextTurn("+$12/mo")),
		mockllm.New("mock-deep", mockllm.TextTurn("Deep review passed.")),
		errTransient,
	)
	if err != nil {
		t.Fatalf("NewReleaseGateGraph(deep): %v", err)
	}
	deepOut, _, _, err := RunSingleTurn(ctx, deepGraph, "alice", "s-deep", "iam-admin-grant")
	if err != nil {
		t.Fatalf("RunSingleTurn(deep): %v", err)
	}
	if !strings.Contains(deepOut, "Deep review passed.") {
		t.Errorf("unexpected deep-path output: %q", deepOut)
	}
}

func TestDynamicNodeAndModeTaskOutputKeyGotcha(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	// 1. DynamicNode + ParallelWorker + RunNode dispatching ModeTask populates OutputKey.
	dynAg, err := NewDynamicOrchestratorAgent(
		mockllm.New("mock-item",
			mockllm.TextTurn("shard-auth-ok"),
			mockllm.TextTurn("shard-billing-ok"),
		),
		mockllm.New("mock-task",
			mockllm.ToolCallTurn("finish_task", map[string]any{"result": "dynamic task complete"}),
		),
	)
	if err != nil {
		t.Fatalf("NewDynamicOrchestratorAgent: %v", err)
	}
	_, _, dynState, err := RunSingleTurn(ctx, dynAg, "alice", "s-dyn", "go")
	if err != nil {
		t.Fatalf("RunSingleTurn(dyn): %v", err)
	}
	gotDyn, err := dynState.Get("task_summary")
	if err != nil {
		t.Fatalf("expected task_summary OutputKey to be set via RunNode: %v", err)
	}
	if m, ok := gotDyn.(map[string]any); !ok || m["result"] != "dynamic task complete" {
		t.Errorf("task_summary = %#v, want map[result:dynamic task complete]", gotDyn)
	}

	// 2. ModeTask sub-agent under ModeChat coordinator populates OutputKey via finish_task.
	taskCoord, err := NewTaskModeCoordinator(
		mockllm.New("mock-coord",
			mockllm.ToolCallTurn("compliance_checker", map[string]any{"request": "verify soc2"}),
			mockllm.TextTurn("Compliance verified."),
		),
		mockllm.New("mock-task",
			mockllm.ToolCallTurn("finish_task", map[string]any{"result": "soc2-green"}),
		),
		"compliance_out",
	)
	if err != nil {
		t.Fatalf("NewTaskModeCoordinator: %v", err)
	}
	_, _, coordState, err := RunSingleTurn(ctx, taskCoord, "alice", "s-task-coord", "verify")
	if err != nil {
		t.Fatalf("RunSingleTurn(taskCoord): %v", err)
	}
	if got, err := coordState.Get("compliance_out"); err != nil {
		t.Errorf("expected compliance_out under ModeChat coordinator: %v", err)
	} else if m, ok := got.(map[string]any); !ok || m["result"] != "soc2-green" {
		t.Errorf("compliance_out = %#v, want map[result:soc2-green]", got)
	}

	// 3. GOTCHA: ModeTask agent directly inside classic sequentialagent leaves OutputKey UNSET
	// because sequentialagent calls subAgent.Run(ctx) instead of RunNode / runTask.
	orphanTaskAgent, err := llmagent.New(llmagent.Config{
		Name:      "orphan_task",
		Mode:      llmagent.ModeTask,
		OutputKey: "orphan_out",
		Model: mockllm.New("mock-orphan",
			mockllm.ToolCallTurn("finish_task", map[string]any{"result": "lost"}),
			mockllm.TextTurn("done"),
		),
	})
	if err != nil {
		t.Fatalf("llmagent.New(orphan): %v", err)
	}
	seqParent, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "seq_parent",
			SubAgents: []agent.Agent{orphanTaskAgent},
		},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New: %v", err)
	}
	_, _, seqState, err := RunSingleTurn(ctx, seqParent, "alice", "s-seq-gotcha", "go")
	if err != nil {
		t.Fatalf("RunSingleTurn(seqParent): %v", err)
	}
	if v, err := seqState.Get("orphan_out"); err == nil {
		t.Errorf("expected orphan_out to remain unset under sequentialagent, got %v", v)
	}

	// 4. GOTCHA: workflow.New rejects ModeTask directly on static graph edges.
	orphanNode, err := workflow.NewAgentNode(orphanTaskAgent, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("NewAgentNode: %v", err)
	}
	if _, err := workflow.New("bad_static_task", workflow.Chain(workflow.Start, orphanNode)); err == nil {
		t.Errorf("expected workflow.New to reject ModeTask as a static graph node")
	}
}

func TestPeerTransferVsAgentTool(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	// A. SubAgents peer transfer: router emits transfer_to_agent(billing_specialist) in shared session.
	peerCoord, err := NewPeerTransferCoordinator(
		mockllm.New("mock-root",
			mockllm.ToolCallTurn("transfer_to_agent", map[string]any{"agent_name": "billing_specialist"}),
		),
		mockllm.New("mock-billing", mockllm.TextTurn("Your CUD discount is 37%.")),
		mockllm.New("mock-infra"),
	)
	if err != nil {
		t.Fatalf("NewPeerTransferCoordinator: %v", err)
	}
	peerOut, peerEvents, _, err := RunSingleTurn(ctx, peerCoord, "alice", "s-peer", "Explain my CUD bill")
	if err != nil {
		t.Fatalf("RunSingleTurn(peer): %v", err)
	}
	if !strings.Contains(peerOut, "37%") {
		t.Errorf("unexpected peer transfer reply: %q", peerOut)
	}
	var sawTransfer bool
	for _, ev := range peerEvents {
		if ev.Actions.TransferToAgent == "billing_specialist" {
			sawTransfer = true
			break
		}
	}
	if !sawTransfer {
		t.Errorf("expected EventActions.TransferToAgent == billing_specialist")
	}

	// B. agenttool.New: specialist executes in isolated child session and returns structured JSON.
	estLLM := mockllm.New("mock-est",
		mockllm.ToolCallTurn("set_model_response", map[string]any{
			"tier":      "medium",
			"rationale": "multi-region schema migration",
		}),
	)
	toolCoord, err := NewAgentToolCoordinator(
		mockllm.New("mock-coord",
			mockllm.ToolCallTurn("slo_estimator", map[string]any{"request": "schema migration"}),
			mockllm.TextTurn("Risk tier is medium; stage rollout across zones."),
		),
		estLLM,
	)
	if err != nil {
		t.Fatalf("NewAgentToolCoordinator: %v", err)
	}
	toolOut, toolEvents, _, err := RunSingleTurn(ctx, toolCoord, "alice", "s-agenttool", "Assess schema migration")
	if err != nil {
		t.Fatalf("RunSingleTurn(toolCoord): %v", err)
	}
	if !strings.Contains(toolOut, "stage rollout") {
		t.Errorf("unexpected agenttool reply: %q", toolOut)
	}
	for _, ev := range toolEvents {
		if ev.Actions.TransferToAgent != "" {
			t.Errorf("agenttool should not emit TransferToAgent, got %q", ev.Actions.TransferToAgent)
		}
	}
}
