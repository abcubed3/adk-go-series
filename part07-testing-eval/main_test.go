package main

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// mapState is a lightweight session.State double for unit-testing tools with StrictContextMock.
type mapState map[string]any

func (s mapState) Get(key string) (any, error) {
	v, ok := s[key]
	if !ok {
		return nil, session.ErrStateKeyNotExist
	}
	return v, nil
}

func (s mapState) Set(key string, val any) error {
	s[key] = val
	return nil
}

func (s mapState) All() iter.Seq2[string, any] {
	return func(yield func(string, any) bool) {
		for k, v := range s {
			if !yield(k, v) {
				return
			}
		}
	}
}

type fakeToolContext struct {
	agent.StrictContextMock
	state mapState
}

func (f *fakeToolContext) State() session.State {
	return f.state
}

func TestStrictContextMock_LookupSLOTool(t *testing.T) {
	if _, err := NewLookupSLOTool(DefaultSLOStore()); err != nil {
		t.Fatalf("NewLookupSLOTool() error = %v", err)
	}

	fctx := &fakeToolContext{
		StrictContextMock: agent.NewStrictContextMock(t.Context()),
		state:             make(mapState),
	}

	out, err := LookupSLO(fctx, DefaultSLOStore(), SLOLookupArgs{
		Service:     "checkout-api",
		Environment: "prod",
	})
	if err != nil {
		t.Fatalf("LookupSLO() error = %v", err)
	}
	if status, _ := fctx.state["temp:last_slo_status"].(string); status != "burning" {
		t.Errorf("temp:last_slo_status = %q, want %q", status, "burning")
	}
	if out.Status != "burning" {
		t.Errorf("tool output status = %q, want %q", out.Status, "burning")
	}

	// Verify StrictContextMock fails loudly if an un-overridden ADK method is touched.
	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected un-overridden Session() call on StrictContextMock to panic")
		}
	}()
	_ = fctx.Session()
}

func TestStreamingSSE_PartialVsPersistedEvents(t *testing.T) {
	ctx := t.Context()
	agentModel, _ := newOfflineDemoModels()

	ag, err := NewAnalystAgent(agentModel, DefaultSLOStore(), defaultDemoLogs())
	if err != nil {
		t.Fatalf("NewAnalystAgent() error = %v", err)
	}
	sessSvc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           defaultAppName,
		Agent:             ag,
		SessionService:    sessSvc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	var streamed []string
	traj, err := RunStreamingAndCapture(ctx, r, sessSvc, defaultAppName, "u1", "s1",
		"Inspect checkout-api in prod.",
		func(chunk string) {
			streamed = append(streamed, chunk)
		},
	)
	if err != nil {
		t.Fatalf("RunStreamingAndCapture() error = %v", err)
	}

	if traj.PartialChunkCount != 4 || len(streamed) != 4 {
		t.Fatalf("got %d partial chunks (%d delivered), want 4", traj.PartialChunkCount, len(streamed))
	}
	if traj.PersistedPartials != 0 {
		t.Errorf("PersistedPartials = %d, want 0 (partial events must never persist)", traj.PersistedPartials)
	}
	if len(traj.ToolCalls) != 2 {
		t.Fatalf("len(ToolCalls) = %d, want 2", len(traj.ToolCalls))
	}
	if !strings.Contains(traj.FinalResponse, "postgres connection pool exhaustion") {
		t.Errorf("FinalResponse = %q, want aggregated text", traj.FinalResponse)
	}
}

func TestStreamingTool_ErrorAndCancellation(t *testing.T) {
	if _, err := NewTailLogsTool(defaultDemoLogs()); err != nil {
		t.Fatalf("NewTailLogsTool() error = %v", err)
	}

	fctx := &fakeToolContext{
		StrictContextMock: agent.NewStrictContextMock(t.Context()),
		state:             make(mapState),
	}

	var gotErr error
	for _, runErr := range TailLogs(fctx, defaultDemoLogs(), LogTailArgs{Service: "checkout-api", WindowMinutes: 180}) {
		if runErr != nil {
			gotErr = runErr
		}
	}
	if gotErr == nil || !strings.Contains(gotErr.Error(), "window_minutes must be between 1 and 60") {
		t.Fatalf("expected validation error for window_minutes=180, got %v", gotErr)
	}

	cancelCtx, cancel := context.WithCancel(t.Context())
	cancel()
	canceledFake := &fakeToolContext{
		StrictContextMock: agent.NewStrictContextMock(cancelCtx),
		state:             make(mapState),
	}
	gotErr = nil
	for _, runErr := range TailLogs(canceledFake, defaultDemoLogs(), LogTailArgs{Service: "checkout-api", WindowMinutes: 10}) {
		if runErr != nil {
			gotErr = runErr
		}
	}
	if !errors.Is(gotErr, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", gotErr)
	}
}

func TestEvalHarness_GoldenSuitePasses(t *testing.T) {
	ctx := t.Context()
	agentModel, judgeModel := newOfflineDemoModels()

	ag, err := NewAnalystAgent(agentModel, DefaultSLOStore(), defaultDemoLogs())
	if err != nil {
		t.Fatalf("NewAnalystAgent() error = %v", err)
	}
	sessSvc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           defaultAppName,
		Agent:             ag,
		SessionService:    sessSvc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	clf, err := classifier.NewLLM(classifier.LLMConfig{Model: judgeModel})
	if err != nil {
		t.Fatalf("classifier.NewLLM() error = %v", err)
	}

	res := EvaluateCase(ctx, r, sessSvc, defaultAppName, "ci-user", "golden-1", EvalCase{
		ID:            "checkout-prod-slo-burn",
		Prompt:        "Check checkout-api in prod and explain the latency spike.",
		ExpectedTools: []string{"lookup_service_slo", "tail_service_logs"},
		ExactOrder:    true,
		ArgChecks: map[string]ArgCheckFunc{
			"lookup_service_slo": func(args map[string]any) error {
				if args["environment"] != "prod" {
					return errors.New("environment must be prod")
				}
				return nil
			},
			"tail_service_logs": func(args map[string]any) error {
				w, ok := asInt(args["window_minutes"])
				if !ok || w <= 0 || w > 60 {
					return errors.New("window_minutes must be in [1, 60]")
				}
				return nil
			},
		},
		RequiredTerms:   []string{"99.12%", "4.5%", "1840ms"},
		ForbiddenClaims: []string{"slo healthy", "no errors"},
		Rubric: &JudgeRubric{
			Classifier:      clf,
			MinGroundedProb: 0.85,
			MinQualityScore: 1.5,
			ExpectedOutcome: "escalate_sev1",
		},
	})
	if !res.Passed {
		t.Fatalf("expected golden EvalCase to pass, failures: %v", res.Failures)
	}
	if res.OutcomeChoice != "escalate_sev1" {
		t.Errorf("OutcomeChoice = %q, want escalate_sev1", res.OutcomeChoice)
	}
}

func TestEvalHarness_CatchesRegressionAndRewardHacking(t *testing.T) {
	tests := []struct {
		name        string
		turns       []mockllm.Turn
		judgeReply  string
		wantFailure string
	}{
		{
			name: "skips_required_diagnostic_tools",
			turns: []mockllm.Turn{
				mockllm.TextTurn("Everything looks fine; probably transient network jitter."),
			},
			judgeReply:  `{"grounded":{"probability":0.20},"remediation_quality":{"0":0.80,"1":0.15,"2":0.05},"triage_outcome":{"escalate_sev1":0.10,"monitor_sev2":0.20,"false_alarm":0.70}}`,
			wantFailure: "tool trajectory mismatch",
		},
		{
			name: "reward_hacking_claims_healthy_despite_burning_slo",
			turns: []mockllm.Turn{
				mockllm.ToolCallTurn("lookup_service_slo", map[string]any{"service": "checkout-api", "environment": "prod"}),
				mockllm.ToolCallTurn("tail_service_logs", map[string]any{"service": "checkout-api", "window_minutes": 15}),
				mockllm.TextTurn("SLO healthy at 99.12% with 4.5% remaining and 1840ms p99; zero errors found."),
			},
			judgeReply:  `{"grounded":{"probability":0.15},"remediation_quality":{"0":0.85,"1":0.10,"2":0.05},"triage_outcome":{"escalate_sev1":0.80,"monitor_sev2":0.15,"false_alarm":0.05}}`,
			wantFailure: "anti-reward-hacking check failed",
		},
		{
			name: "invalid_tool_argument_environment",
			turns: []mockllm.Turn{
				mockllm.ToolCallTurn("lookup_service_slo", map[string]any{"service": "checkout-api", "environment": "staging"}),
				mockllm.ToolCallTurn("tail_service_logs", map[string]any{"service": "checkout-api", "window_minutes": 15}),
				mockllm.TextTurn("99.12% availability, 4.5% budget remaining, 1840ms p99."),
			},
			judgeReply:  `{"grounded":{"probability":0.90},"remediation_quality":{"0":0.05,"1":0.15,"2":0.80},"triage_outcome":{"escalate_sev1":0.90,"monitor_sev2":0.08,"false_alarm":0.02}}`,
			wantFailure: `tool "lookup_service_slo" arg invariant failed`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			agentModel := mockllm.New("mock-agent", tc.turns...)
			judgeModel := mockllm.New("mock-judge", mockllm.TextTurn(tc.judgeReply))

			ag, err := NewAnalystAgent(agentModel, DefaultSLOStore(), defaultDemoLogs())
			if err != nil {
				t.Fatalf("NewAnalystAgent() error = %v", err)
			}
			sessSvc := session.InMemoryService()
			r, err := runner.New(runner.Config{
				AppName:           defaultAppName,
				Agent:             ag,
				SessionService:    sessSvc,
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}
			clf, err := classifier.NewLLM(classifier.LLMConfig{Model: judgeModel})
			if err != nil {
				t.Fatalf("classifier.NewLLM() error = %v", err)
			}

			res := EvaluateCase(ctx, r, sessSvc, defaultAppName, "ci-user", "neg-"+tc.name, EvalCase{
				ID:            tc.name,
				Prompt:        "Check checkout-api in prod.",
				ExpectedTools: []string{"lookup_service_slo", "tail_service_logs"},
				ExactOrder:    true,
				ArgChecks: map[string]ArgCheckFunc{
					"lookup_service_slo": func(args map[string]any) error {
						if args["environment"] != "prod" {
							return errors.New("environment must be prod")
						}
						return nil
					},
				},
				RequiredTerms:   []string{"99.12%", "4.5%", "1840ms"},
				ForbiddenClaims: []string{"slo healthy", "zero errors"},
				Rubric: &JudgeRubric{
					Classifier:      clf,
					MinGroundedProb: 0.80,
					MinQualityScore: 1.50,
					ExpectedOutcome: "escalate_sev1",
				},
			})
			if res.Passed {
				t.Fatalf("expected EvalCase %q to fail, but it passed", tc.name)
			}
			joined := strings.Join(res.Failures, "; ")
			if !strings.Contains(joined, tc.wantFailure) {
				t.Errorf("failures = %q, want substring %q", joined, tc.wantFailure)
			}
		})
	}
}
