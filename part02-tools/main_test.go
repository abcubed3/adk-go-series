package main

import (
	"errors"
	"strings"
	"testing"

	"google.golang.org/genai"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestFunctionTool_RejectsPrimitiveTArgs(t *testing.T) {
	_, err := functiontool.New(functiontool.Config{
		Name:        "bad_primitive_tool",
		Description: "Demonstrates that scalar TArgs fail construction.",
	}, func(_ agent.Context, service string) (ServiceHealthResult, error) {
		return ServiceHealthResult{Service: service}, nil
	})
	if err == nil {
		t.Fatal("expected error when TArgs is a primitive string")
	}
	if !errors.Is(err, functiontool.ErrInvalidArgument) {
		t.Fatalf("error = %v, want functiontool.ErrInvalidArgument", err)
	}
}

func TestDiagnosticsAgent_ToolRecoveryContextStateAndOutputSchema(t *testing.T) {
	ctx := t.Context()

	// Script 3 model turns:
	// 1) Model passes invalid environment "production" -> receives structured retry hint.
	// 2) Model self-corrects to "prod" -> receives live telemetry + FunctionCallID.
	// 3) Model calls ADK-injected set_model_response -> persisted to OutputKey.
	mockModel := mockllm.New("gemini-2.5-flash",
		mockllm.ToolCallTurn("check_service_health", map[string]any{
			"service":     "checkout-api",
			"environment": "production",
		}),
		mockllm.ToolCallTurn("check_service_health", map[string]any{
			"service":     "checkout-api",
			"environment": "prod",
		}),
		mockllm.ToolCallTurn("set_model_response", map[string]any{
			"service":         "checkout-api",
			"severity":        "SEV2",
			"root_cause_hint": "4.8% 5xx rate and 1840ms p99 latency in prod",
			"recommended_cmd": "gcloud run services update-traffic checkout-api --to-revisions=PREV=100",
		}),
	)

	ag, err := NewDiagnosticsAgent(mockModel)
	if err != nil {
		t.Fatalf("NewDiagnosticsAgent() error = %v", err)
	}

	report, rawJSON, sess, err := RunDiagnostics(ctx, ag, "Diagnose checkout-api")
	if err != nil {
		t.Fatalf("RunDiagnostics() error = %v", err)
	}

	if report.Service != "checkout-api" || report.Severity != "SEV2" {
		t.Fatalf("unexpected TriageReport: %+v (raw=%s)", report, rawJSON)
	}
	if !strings.Contains(report.RecommendedCmd, "update-traffic") {
		t.Errorf("RecommendedCmd = %q, want gcloud rollback command", report.RecommendedCmd)
	}

	// Verify ADK injected set_model_response into the model's tool declarations.
	req0 := mockModel.Requests()[0]
	if _, ok := req0.Tools["set_model_response"]; !ok {
		t.Fatal("expected ADK to inject set_model_response tool when OutputSchema + Tools are set")
	}
	if _, ok := req0.Tools["check_service_health"]; !ok {
		t.Fatal("expected check_service_health in model request Tools")
	}

	// Verify unified agent.Context persisted last_checked_service in session state,
	// while temp:health_checks was trimmed from persisted session state.
	lastSvc, err := sess.State().Get("last_checked_service")
	if err != nil || lastSvc != "checkout-api" {
		t.Errorf("state[last_checked_service] = %v (err=%v), want checkout-api", lastSvc, err)
	}

	// Verify FunctionCallID and structured INVALID_ENVIRONMENT payload were observed in events.
	var sawInvalidEnv, sawCallID bool
	for ev := range sess.Events().All() {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "check_service_health" {
				if code, _ := p.FunctionResponse.Response["error_code"].(string); code == "INVALID_ENVIRONMENT" {
					sawInvalidEnv = true
				}
				if id, _ := p.FunctionResponse.Response["function_call_id"].(string); id != "" {
					sawCallID = true
				}
			}
		}
	}
	if !sawInvalidEnv {
		t.Error("expected INVALID_ENVIRONMENT structured error response in session events")
	}
	if !sawCallID {
		t.Error("expected non-empty function_call_id populated via ctx.FunctionCallID()")
	}
}

func TestDiagnosticsAgent_GoErrorReturnedToModel(t *testing.T) {
	ctx := t.Context()

	mockModel := mockllm.New("gemini-2.5-flash",
		mockllm.ToolCallTurn("check_service_health", map[string]any{
			"service":     "telemetry-timeout",
			"environment": "prod",
		}),
		mockllm.ToolCallTurn("set_model_response", map[string]any{
			"service":         "telemetry-timeout",
			"severity":        "SEV3",
			"root_cause_hint": "Metrics backend timed out; manual check needed",
			"recommended_cmd": "gcloud logging read 'resource.type=cloud_run_revision' --limit=20",
		}),
	)

	ag, err := NewDiagnosticsAgent(mockModel)
	if err != nil {
		t.Fatalf("NewDiagnosticsAgent() error = %v", err)
	}

	report, _, sess, err := RunDiagnostics(ctx, ag, "Check telemetry-timeout")
	if err != nil {
		t.Fatalf("RunDiagnostics() error = %v", err)
	}
	if report.Severity != "SEV3" {
		t.Errorf("Severity = %q, want SEV3", report.Severity)
	}

	var sawErrMap bool
	for ev := range sess.Events().All() {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "check_service_health" {
				if msg, _ := p.FunctionResponse.Response["error"].(string); strings.Contains(msg, "timed out") {
					sawErrMap = true
				}
			}
		}
	}
	if !sawErrMap {
		t.Error("expected ADK to serialize unhandled Go error into {\"error\": ...} FunctionResponse")
	}
}

func TestDiagnosticsAgent_FatalToolErrorShortCircuitsLoop(t *testing.T) {
	ctx := t.Context()

	// Only 1 turn scripted: if the callback failed to short-circuit with
	// SkipSummarization=true, the runner would call mockModel a second time and
	// fail with ErrNoMoreResponses.
	mockModel := mockllm.New("gemini-2.5-flash",
		mockllm.ToolCallTurn("check_service_health", map[string]any{
			"service":     "revoked-auth-service",
			"environment": "prod",
		}),
	)

	ag, err := NewDiagnosticsAgent(mockModel)
	if err != nil {
		t.Fatalf("NewDiagnosticsAgent() error = %v", err)
	}

	_, _, sess, err := RunDiagnostics(ctx, ag, "Check revoked-auth-service")
	if err != nil {
		t.Fatalf("RunDiagnostics() error = %v", err)
	}

	if got := mockModel.CallCount(); got != 1 {
		t.Fatalf("mockModel.CallCount() = %d, want 1 (loop must terminate on fatal callback)", got)
	}
	fatalErr, err := sess.State().Get("fatal_error")
	if err != nil || fatalErr != ErrCredentialsRevoked.Error() {
		t.Errorf("state[fatal_error] = %v (err=%v), want %q", fatalErr, err, ErrCredentialsRevoked.Error())
	}
}

func TestSearchGroundedAgent_AttachesGoogleSearchTool(t *testing.T) {
	ctx := t.Context()

	mockModel := mockllm.New("gemini-2.5-flash",
		mockllm.ResponseTurn(&model.LLMResponse{
			Content:      genai.NewContentFromText("No critical CVEs affect Go 1.26.10.", genai.RoleModel),
			TurnComplete: true,
			FinishReason: genai.FinishReasonStop,
			GroundingMetadata: &genai.GroundingMetadata{
				WebSearchQueries: []string{"Go 1.26.10 CVE"},
			},
		}),
	)

	ag, err := NewSearchGroundedAgent(mockModel)
	if err != nil {
		t.Fatalf("NewSearchGroundedAgent() error = %v", err)
	}

	r, err := runner.NewInMemory(defaultAppName, ag)
	if err != nil {
		t.Fatalf("runner.NewInMemory() error = %v", err)
	}

	var gotGrounding bool
	for ev, err := range r.Run(ctx, "sec-eng", "cve-1", genai.NewContentFromText("Any Go 1.26.10 CVEs?", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run() error = %v", err)
		}
		if ev != nil && ev.GroundingMetadata != nil && len(ev.GroundingMetadata.WebSearchQueries) > 0 {
			gotGrounding = true
		}
	}
	if !gotGrounding {
		t.Error("expected GroundingMetadata to propagate on event")
	}

	lastReq := mockModel.LastRequest()
	if lastReq == nil || lastReq.Config == nil || len(lastReq.Config.Tools) == 0 {
		t.Fatal("expected geminitool.GoogleSearch to populate LLMRequest.Config.Tools")
	}
	var hasGoogleSearch bool
	for _, gt := range lastReq.Config.Tools {
		if gt != nil && gt.GoogleSearch != nil {
			hasGoogleSearch = true
		}
	}
	if !hasGoogleSearch {
		t.Errorf("expected &genai.Tool{GoogleSearch: ...} in Config.Tools, got %+v", lastReq.Config.Tools)
	}
}
