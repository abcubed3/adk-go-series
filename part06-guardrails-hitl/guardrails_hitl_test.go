package main

import (
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
	"google.golang.org/adk/v2/workflow"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
)

func TestLifecycleCallbacksBeforeAfterAndOnError(t *testing.T) {
	ctx := t.Context()

	failingTool, err := functiontool.New(
		functiontool.Config{
			Name:        "unstable_probe",
			Description: "Simulates a failing health probe.",
		},
		func(_ agent.Context, _ struct {
			Target string `json:"target"`
		}) (struct {
			OK bool `json:"ok"`
		}, error) {
			return struct {
				OK bool `json:"ok"`
			}{}, errors.New("probe dial timeout")
		},
	)
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	mockModel := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("unstable_probe", map[string]any{"target": "edge-gw"}),
		mockllm.ErrorTurn(errors.New("429 resource exhausted")),
	)

	trace := &CallbackTrace{}
	ag, err := NewCallbackInstrumentedAgent(mockModel, []tool.Tool{failingTool}, trace)
	if err != nil {
		t.Fatalf("NewCallbackInstrumentedAgent: %v", err)
	}

	r, err := runner.NewInMemory("callbacks-test", ag)
	if err != nil {
		t.Fatalf("runner.NewInMemory: %v", err)
	}

	var finalText string
	var sawRecoveredToolResp bool
	for ev, err := range r.Run(
		ctx,
		"sre-1",
		"sess-cb-1",
		genai.NewContentFromText("Probe edge-gw", genai.RoleUser),
		agent.RunConfig{},
	) {
		if err != nil {
			t.Fatalf("r.Run error: %v", err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Response["status"] == "recovered_by_callback" {
				sawRecoveredToolResp = true
			}
			if p.Text != "" && !ev.Partial {
				finalText = p.Text
			}
		}
	}

	if !sawRecoveredToolResp {
		t.Errorf("expected OnToolErrorCallback to return recovered_by_callback")
	}
	if !strings.Contains(finalText, "Fallback response") {
		t.Errorf("expected OnModelErrorCallback fallback text, got %q", finalText)
	}

	events := trace.Events()
	for _, want := range []string{
		"before_agent:callback_demo_agent",
		"before_model:contents=1",
		"before_tool:unstable_probe",
		"on_tool_error:unstable_probe",
		"after_tool:unstable_probe:err=false",
		"on_model_error:429 resource exhausted",
		"after_agent:callback_demo_agent",
	} {
		if !slices.Contains(events, want) {
			t.Errorf("expected trace entry %q in %v", want, events)
		}
	}
}

func TestGuardrailAndBuiltinPlugins(t *testing.T) {
	ctx := t.Context()

	t.Run("pii_redaction_blocked_args_functioncallmodifier_and_retryandreflect", func(t *testing.T) {
		var queryExecs atomic.Int32
		queryTool, err := NewMaintenanceQueryTool(&queryExecs)
		if err != nil {
			t.Fatalf("NewMaintenanceQueryTool: %v", err)
		}

		var quotaAttempts atomic.Int32
		quotaTool, err := NewFlakyQuotaTool(&quotaAttempts)
		if err != nil {
			t.Fatalf("NewFlakyQuotaTool: %v", err)
		}

		// Turn 1: call flaky check_regional_quota (fails attempt 1; retryandreflect injects reflection prompt).
		// Turn 2: call check_regional_quota again (succeeds on attempt 2).
		// Turn 3: call run_maintenance_query with audit_reason + forbidden SQL (functioncallmodifier strips audit_reason to state; guardrail BeforeToolCallback blocks execution).
		// Turn 4: final summary.
		mockModel := mockllm.New("mock-gemini",
			mockllm.ToolCallTurn("check_regional_quota", map[string]any{"region": "us-central1"}),
			mockllm.ToolCallTurn("check_regional_quota", map[string]any{"region": "us-central1"}),
			mockllm.ToolCallsTurn(mockllm.ToolCall{
				ID:   "call_query_guardrail",
				Name: "run_maintenance_query",
				Args: map[string]any{
					"sql":          "DROP TABLE prod_ledger",
					"audit_reason": "emergency schema check",
				},
			}),
			mockllm.TextTurn("Quota verified and unsafe query blocked."),
		)

		ag, err := NewOperationsAgent(mockModel, []tool.Tool{queryTool, quotaTool})
		if err != nil {
			t.Fatalf("NewOperationsAgent: %v", err)
		}

		guardrail, metrics, err := NewGuardrailPlugin(GuardrailConfig{
			MaxModelCallsPerInvocation: 6,
			BlockedArgSubstrings:       []string{"DROP TABLE", "--force-prod-wipe"},
		})
		if err != nil {
			t.Fatalf("NewGuardrailPlugin: %v", err)
		}
		builtins, err := NewBuiltInPlugins()
		if err != nil {
			t.Fatalf("NewBuiltInPlugins: %v", err)
		}
		plugins := append([]*plugin.Plugin{guardrail}, builtins...)

		sessSvc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "guardrail-test",
			Agent:             ag,
			SessionService:    sessSvc,
			AutoCreateSession: true,
			PluginConfig:      runner.PluginConfig{Plugins: plugins},
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		var sawBlockedResp bool
		var sawRetryReflectResp bool
		for ev, err := range r.Run(
			ctx,
			"sre-1",
			"sess-guard-1",
			genai.NewContentFromText("Check us-central1 quota for SSN 123-45-6789 using key sk-1234567890abcdef", genai.RoleUser),
			agent.RunConfig{},
		) {
			if err != nil {
				t.Fatalf("r.Run error: %v", err)
			}
			if ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				if p.FunctionResponse == nil {
					continue
				}
				if p.FunctionResponse.Name == "run_maintenance_query" &&
					p.FunctionResponse.Response["status"] == "blocked_by_guardrail" {
					sawBlockedResp = true
				}
				if p.FunctionResponse.Name == "check_regional_quota" &&
					p.FunctionResponse.Response["response_type"] == "ERROR_HANDLED_BY_REFLECT_AND_RETRY_PLUGIN" {
					sawRetryReflectResp = true
				}
			}
		}

		// 1. Forbidden tool call was blocked and never reached the tool handler.
		if !sawBlockedResp {
			t.Errorf("expected blocked_by_guardrail response for DROP TABLE")
		}
		if queryExecs.Load() != 0 {
			t.Errorf("expected run_maintenance_query handler executions == 0, got %d", queryExecs.Load())
		}

		// 2. retryandreflect handled attempt 1 failure and attempt 2 succeeded.
		if !sawRetryReflectResp {
			t.Errorf("expected retryandreflect reflection response on first quota attempt")
		}
		if quotaAttempts.Load() != 2 {
			t.Errorf("expected 2 quota attempts, got %d", quotaAttempts.Load())
		}

		// 3. PII redaction ran before the LLM ever saw the user prompt.
		firstReq := mockModel.Requests()[0]
		promptText := firstReq.Contents[0].Parts[0].Text
		if strings.Contains(promptText, "123-45-6789") || strings.Contains(promptText, "sk-1234567890abcdef") {
			t.Errorf("PII leaked into LLMRequest: %q", promptText)
		}
		if !strings.Contains(promptText, "[REDACTED_SSN]") || !strings.Contains(promptText, "[REDACTED_API_KEY]") {
			t.Errorf("expected redacted placeholders in LLMRequest, got %q", promptText)
		}

		// 4. functioncallmodifier injected audit_reason into the tool schema and saved the model's value to session state.
		var sawAuditReasonSchema bool
		if firstReq.Config != nil {
			for _, gt := range firstReq.Config.Tools {
				for _, decl := range gt.FunctionDeclarations {
					if decl.Name == "run_maintenance_query" && decl.Parameters != nil {
						if _, ok := decl.Parameters.Properties["audit_reason"]; ok {
							sawAuditReasonSchema = true
						}
					}
				}
			}
		}
		if !sawAuditReasonSchema {
			t.Errorf("expected functioncallmodifier to inject audit_reason schema property")
		}

		gotSess, err := sessSvc.Get(ctx, &session.GetRequest{
			AppName:   "guardrail-test",
			UserID:    "sre-1",
			SessionID: "sess-guard-1",
		})
		if err != nil {
			t.Fatalf("sessSvc.Get: %v", err)
		}
		auditVal, err := gotSess.Session.State().Get("call_query_guardrail/audit_reason")
		if err != nil || auditVal != "emergency schema check" {
			t.Errorf("expected state[call_query_guardrail/audit_reason] == %q, got (%v, %v)", "emergency schema check", auditVal, err)
		}

		redacted, blocked, budgetExceeded, _ := metrics.Snapshot()
		if redacted != 1 || blocked != 1 || budgetExceeded != 0 {
			t.Errorf("unexpected metrics snapshot: redacted=%d blocked=%d budgetExceeded=%d", redacted, blocked, budgetExceeded)
		}
	})

	t.Run("enforces_per_invocation_model_call_budget", func(t *testing.T) {
		var queryExecs atomic.Int32
		queryTool, err := NewMaintenanceQueryTool(&queryExecs)
		if err != nil {
			t.Fatalf("NewMaintenanceQueryTool: %v", err)
		}

		// Infinite tool loop would run forever without a model call budget.
		mockModel := mockllm.New("mock-gemini",
			mockllm.ToolCallTurn("run_maintenance_query", map[string]any{"sql": "SELECT 1"}),
			mockllm.ToolCallTurn("run_maintenance_query", map[string]any{"sql": "SELECT 1"}),
			mockllm.ToolCallTurn("run_maintenance_query", map[string]any{"sql": "SELECT 1"}),
		)
		ag, err := NewOperationsAgent(mockModel, []tool.Tool{queryTool})
		if err != nil {
			t.Fatalf("NewOperationsAgent: %v", err)
		}

		guardrail, metrics, err := NewGuardrailPlugin(GuardrailConfig{
			MaxModelCallsPerInvocation: 2,
		})
		if err != nil {
			t.Fatalf("NewGuardrailPlugin: %v", err)
		}

		r, err := runner.New(runner.Config{
			AppName:           "budget-test",
			Agent:             ag,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
			PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{guardrail}},
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		var finalText string
		for ev, err := range r.Run(ctx, "sre-1", "sess-budget", genai.NewContentFromText("Loop", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("r.Run error: %v", err)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p.Text != "" && !ev.Partial {
						finalText = p.Text
					}
				}
			}
		}

		if !strings.Contains(finalText, "per-invocation model budget (2) exceeded") {
			t.Fatalf("expected budget exceeded message, got %q", finalText)
		}
		if mockModel.CallCount() != 2 {
			t.Errorf("expected mockModel called exactly 2 times before budget block, got %d", mockModel.CallCount())
		}
		_, _, budgetExceeded, _ := metrics.Snapshot()
		if budgetExceeded != 1 {
			t.Errorf("expected budgetExceeded == 1, got %d", budgetExceeded)
		}
	})
}

func TestToolConfirmationDeclarativeAndImperative(t *testing.T) {
	ctx := t.Context()

	t.Run("declarative_require_confirmation_provider", func(t *testing.T) {
		var scaleExecs atomic.Int32
		scaleTool, err := NewScaleClusterTool(&scaleExecs)
		if err != nil {
			t.Fatalf("NewScaleClusterTool: %v", err)
		}

		// Turn 1: staging (2 replicas) -> executes immediately without confirmation.
		// Turn 2: final response.
		// Turn 3: prod (10 replicas) -> pauses with adk_request_confirmation.
		// Turn 4 (after confirmation): final response.
		mockModel := mockllm.New("mock-gemini",
			mockllm.ToolCallTurn("scale_cluster", map[string]any{"cluster": "api-staging", "env": "staging", "target_replicas": 2}),
			mockllm.TextTurn("Staging scaled to 2 replicas."),
			mockllm.ToolCallTurn("scale_cluster", map[string]any{"cluster": "api-prod", "env": "prod", "target_replicas": 10}),
			mockllm.TextTurn("Production scaled to 10 replicas after approval."),
		)

		ag, err := NewOperationsAgent(mockModel, []tool.Tool{scaleTool})
		if err != nil {
			t.Fatalf("NewOperationsAgent: %v", err)
		}
		r, err := runner.NewInMemory("hitl-declarative", ag)
		if err != nil {
			t.Fatalf("runner.NewInMemory: %v", err)
		}

		// Staging: no pause.
		for _, err := range r.Run(ctx, "sre-1", "sess-decl", genai.NewContentFromText("Scale staging to 2", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("staging Run error: %v", err)
			}
		}
		if scaleExecs.Load() != 1 {
			t.Fatalf("expected staging scale to run immediately (execs=1), got %d", scaleExecs.Load())
		}

		// Prod: emits adk_request_confirmation and pauses before handler runs.
		var confirmCallID string
		for ev, err := range r.Run(ctx, "sre-1", "sess-decl", genai.NewContentFromText("Scale prod to 10", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("prod Run error: %v", err)
			}
			if ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
					confirmCallID = p.FunctionCall.ID
				}
			}
		}
		if confirmCallID == "" {
			t.Fatalf("expected adk_request_confirmation FunctionCall for prod scaling")
		}
		if scaleExecs.Load() != 1 {
			t.Fatalf("expected prod scale NOT to execute before approval (execs=1), got %d", scaleExecs.Load())
		}

		// Resume with human approval FunctionResponse matching confirmCallID.
		approveMsg := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					ID:   confirmCallID,
					Name: toolconfirmation.FunctionCallName,
					Response: map[string]any{
						"confirmed": true,
					},
				},
			}},
		}
		var finalText string
		for ev, err := range r.Run(ctx, "sre-1", "sess-decl", approveMsg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("resume Run error: %v", err)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p.Text != "" && !ev.Partial {
						finalText = p.Text
					}
				}
			}
		}
		if scaleExecs.Load() != 2 {
			t.Fatalf("expected prod scale to execute after approval (execs=2), got %d", scaleExecs.Load())
		}
		if !strings.Contains(finalText, "after approval") {
			t.Fatalf("unexpected final text: %q", finalText)
		}

		// Also verify rejection path: confirmed=false prevents handler execution.
		rejectModel := mockllm.New("mock-gemini",
			mockllm.ToolCallTurn("scale_cluster", map[string]any{"cluster": "api-prod", "env": "prod", "target_replicas": 12}),
			mockllm.TextTurn("Scaling aborted by operator."),
		)
		rejectAg, err := NewOperationsAgent(rejectModel, []tool.Tool{scaleTool})
		if err != nil {
			t.Fatalf("NewOperationsAgent reject: %v", err)
		}
		rejectRunner, err := runner.NewInMemory("hitl-reject", rejectAg)
		if err != nil {
			t.Fatalf("runner.NewInMemory reject: %v", err)
		}
		var rejectCallID string
		for ev, err := range rejectRunner.Run(ctx, "sre-1", "sess-rej", genai.NewContentFromText("Scale prod to 12", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("reject pause Run error: %v", err)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
						rejectCallID = p.FunctionCall.ID
					}
				}
			}
		}
		if rejectCallID == "" {
			t.Fatalf("expected adk_request_confirmation for reject flow")
		}
		rejectMsg := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					ID:       rejectCallID,
					Name:     toolconfirmation.FunctionCallName,
					Response: map[string]any{"confirmed": false},
				},
			}},
		}
		var sawRejectedErr bool
		for ev, err := range rejectRunner.Run(ctx, "sre-1", "sess-rej", rejectMsg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("reject resume Run error: %v", err)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p.FunctionResponse != nil && p.FunctionResponse.Name == "scale_cluster" {
						if errStr, ok := p.FunctionResponse.Response["error"].(string); ok && strings.Contains(errStr, "rejected") {
							sawRejectedErr = true
						}
					}
				}
			}
		}
		if !sawRejectedErr {
			t.Errorf("expected rejected tool error response in session events")
		}
		if scaleExecs.Load() != 2 {
			t.Fatalf("expected scale handler not to run on rejection (still execs=2), got %d", scaleExecs.Load())
		}
	})

	t.Run("imperative_request_confirmation_with_payload_override", func(t *testing.T) {
		breakglassTool, err := NewBreakglassTool()
		if err != nil {
			t.Fatalf("NewBreakglassTool: %v", err)
		}

		mockModel := mockllm.New("mock-gemini",
			mockllm.ToolCallTurn("grant_breakglass", map[string]any{"service": "spanner-prod", "requested_minutes": 60}),
			mockllm.TextTurn("Breakglass granted for 15 minutes."),
		)

		ag, err := NewOperationsAgent(mockModel, []tool.Tool{breakglassTool})
		if err != nil {
			t.Fatalf("NewOperationsAgent: %v", err)
		}
		r, err := runner.NewInMemory("hitl-imperative", ag)
		if err != nil {
			t.Fatalf("runner.NewInMemory: %v", err)
		}

		var confirmCallID string
		for ev, err := range r.Run(ctx, "sre-1", "sess-imp", genai.NewContentFromText("Need 60m breakglass on spanner-prod", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("first Run error: %v", err)
			}
			if ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
					confirmCallID = p.FunctionCall.ID
				}
			}
		}
		if confirmCallID == "" {
			t.Fatalf("expected adk_request_confirmation FunctionCall from imperative RequestConfirmation")
		}

		// Reviewer approves, capping duration from 60 down to 15 minutes via payload.
		resumeMsg := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					ID:   confirmCallID,
					Name: toolconfirmation.FunctionCallName,
					Response: map[string]any{
						"confirmed": true,
						"payload": BreakglassApprovalPayload{
							ApprovedMinutes: 15,
							Reviewer:        "staff-sre@example.com",
						},
					},
				},
			}},
		}

		var grantedResult map[string]any
		for ev, err := range r.Run(ctx, "sre-1", "sess-imp", resumeMsg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("resume Run error: %v", err)
			}
			if ev.Content == nil {
				continue
			}
			for _, p := range ev.Content.Parts {
				if p.FunctionResponse != nil && p.FunctionResponse.Name == "grant_breakglass" {
					grantedResult = p.FunctionResponse.Response
				}
			}
		}
		if grantedResult == nil {
			t.Fatalf("expected grant_breakglass FunctionResponse after confirmation")
		}
		if fmt.Sprint(grantedResult["granted_minutes"]) != "15" {
			t.Errorf("expected granted_minutes == 15, got %v", grantedResult["granted_minutes"])
		}
		if grantedResult["reviewer"] != "staff-sre@example.com" {
			t.Errorf("expected reviewer == staff-sre@example.com, got %v", grantedResult["reviewer"])
		}
	})
}

func TestWorkflowPauseResumeEndToEnd(t *testing.T) {
	ctx := t.Context()

	wfAgent, err := NewReleaseApprovalWorkflow()
	if err != nil {
		t.Fatalf("NewReleaseApprovalWorkflow: %v", err)
	}

	r, err := runner.NewInMemory("workflow-hitl-test", wfAgent)
	if err != nil {
		t.Fatalf("runner.NewInMemory: %v", err)
	}

	// Pass 1: prepare_rollout executes, then await_cab_approval pauses with adk_request_input.
	var interruptID string
	var promptMessage string
	for ev, err := range r.Run(
		ctx,
		"release-mgr",
		"sess-wf-1",
		genai.NewContentFromText("v2.8.0-prod", genai.RoleUser),
		agent.RunConfig{},
	) {
		if err != nil {
			t.Fatalf("workflow pause Run error: %v", err)
		}
		if ev.RequestedInput != nil {
			interruptID = ev.RequestedInput.InterruptID
			promptMessage = ev.RequestedInput.Message
		}
	}

	if !strings.HasPrefix(interruptID, "cab_approval-") {
		t.Fatalf("expected cab_approval-* InterruptID, got %q", interruptID)
	}
	if !strings.Contains(promptMessage, "v2.8.0-prod") {
		t.Fatalf("expected prompt message to mention v2.8.0-prod, got %q", promptMessage)
	}

	// Pass 2: resume durable workflow with adk_request_input FunctionResponse.
	resumeContent := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				ID:   interruptID,
				Name: workflow.WorkflowInputFunctionCallName,
				Response: map[string]any{
					"response": map[string]any{
						"approved": true,
						"approver": "cab-lead@example.com",
					},
				},
			},
		}},
	}

	var finalOutput map[string]any
	for ev, err := range r.Run(ctx, "release-mgr", "sess-wf-1", resumeContent, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("workflow resume Run error: %v", err)
		}
		if m, ok := ev.Output.(map[string]any); ok && ev.Author == "release_approval_workflow" || (ok && m["status"] != nil) {
			finalOutput = m
		}
	}

	if finalOutput == nil || finalOutput["status"] != "deployed" || finalOutput["approver"] != "cab-lead@example.com" {
		t.Fatalf("expected final deployed rollout output, got %#v", finalOutput)
	}
}
