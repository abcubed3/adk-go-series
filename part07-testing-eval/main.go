// Package main implements Part 7 of the "Google ADK in Go (v2.8.0)" series:
// StreamingModeSSE, functiontool.NewStreaming, agent.StrictContextMock,
// trajectory assertions, and an exp/classifier LLM-as-a-judge evaluation harness.
package main

import (
	"context"
	"flag"
	"fmt"
	"iter"
	"log"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"google.golang.org/genai"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

const (
	defaultAppName   = "incident-eval-harness"
	defaultModelName = "gemini-2.5-flash"
)

// SLOReport represents service reliability telemetry returned by lookup_service_slo.
type SLOReport struct {
	Service                 string  `json:"service"`
	Environment             string  `json:"environment"`
	AvailabilityPct         float64 `json:"availability_pct"`
	ErrorBudgetRemainingPct float64 `json:"error_budget_remaining_pct"`
	P99LatencyMs            int     `json:"p99_latency_ms"`
	Status                  string  `json:"status"`
}

// SLOLookupArgs defines the JSON-schema-backed arguments for lookup_service_slo.
type SLOLookupArgs struct {
	Service     string `json:"service" jsonschema:"Target microservice name (e.g. checkout-api)"`
	Environment string `json:"environment" jsonschema:"Deployment environment: prod, staging, or dev"`
}

// LogTailArgs defines the arguments for the streaming tail_service_logs tool.
type LogTailArgs struct {
	Service       string `json:"service" jsonschema:"Target microservice name"`
	WindowMinutes int    `json:"window_minutes" jsonschema:"Lookback window in minutes (1-60)"`
}

// SLOStore provides deterministic SLO lookups for tools and unit tests.
type SLOStore map[string]SLOReport

// DefaultSLOStore returns a small in-memory telemetry fixture.
func DefaultSLOStore() SLOStore {
	return SLOStore{
		"checkout-api:prod": {
			Service:                 "checkout-api",
			Environment:             "prod",
			AvailabilityPct:         99.12,
			ErrorBudgetRemainingPct: 4.5,
			P99LatencyMs:            1840,
			Status:                  "burning",
		},
	}
}

// LookupSLO executes the core lookup_service_slo logic against agent.Context,
// making it directly unit-testable with agent.StrictContextMock.
func LookupSLO(ctx agent.Context, store SLOStore, args SLOLookupArgs) (SLOReport, error) {
	if args.Service == "" {
		return SLOReport{}, fmt.Errorf("service name must not be empty")
	}
	env := args.Environment
	if env == "" {
		env = "prod"
	}
	key := args.Service + ":" + env
	report, ok := store[key]
	if !ok {
		return SLOReport{}, fmt.Errorf("no SLO telemetry found for %s", key)
	}
	// Record the inspected SLO status in temporary invocation state so unit
	// tests can verify state side effects via agent.StrictContextMock.
	if err := ctx.State().Set("temp:last_slo_status", report.Status); err != nil {
		return SLOReport{}, fmt.Errorf("persist temp:last_slo_status: %w", err)
	}
	return report, nil
}

// NewLookupSLOTool constructs lookup_service_slo using functiontool.New.
func NewLookupSLOTool(store SLOStore) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "lookup_service_slo",
		Description: "Fetch availability, remaining error budget, and p99 latency for a service.",
	}, func(ctx agent.Context, args SLOLookupArgs) (SLOReport, error) {
		return LookupSLO(ctx, store, args)
	})
}

// TailLogs streams recent error log lines over iter.Seq2[string, error] and
// respects context cancellation on every yielded line.
func TailLogs(ctx agent.Context, linesByService map[string][]string, args LogTailArgs) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		if args.WindowMinutes <= 0 || args.WindowMinutes > 60 {
			yield("", fmt.Errorf("window_minutes must be between 1 and 60, got %d", args.WindowMinutes))
			return
		}
		lines := linesByService[args.Service]
		if len(lines) == 0 {
			yield("INFO no matching error lines\n", nil)
			return
		}
		for _, line := range lines {
			if err := ctx.Err(); err != nil {
				yield("", err)
				return
			}
			if !yield(line+"\n", nil) {
				return
			}
		}
	}
}

// NewTailLogsTool constructs a streaming tool using functiontool.NewStreaming.
// Under Runner.Run (even with StreamingModeSSE), ADK buffers streamed chunks
// into the FunctionResponse {"result": ...}; under Runner.RunLive, each chunk
// is forwarded incrementally to the active live session.
func NewTailLogsTool(linesByService map[string][]string) (tool.Tool, error) {
	return functiontool.NewStreaming(functiontool.Config{
		Name:        "tail_service_logs",
		Description: "Stream recent error log lines for a service over a bounded lookback window.",
	}, func(ctx agent.Context, args LogTailArgs) iter.Seq2[string, error] {
		return TailLogs(ctx, linesByService, args)
	})
}

// NewAnalystAgent builds the incident diagnostics LLMAgent wired with SLO and log tools.
func NewAnalystAgent(m model.LLM, store SLOStore, logs map[string][]string) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new analyst agent: model must not be nil")
	}
	sloTool, err := NewLookupSLOTool(store)
	if err != nil {
		return nil, fmt.Errorf("build slo tool: %w", err)
	}
	tailTool, err := NewTailLogsTool(logs)
	if err != nil {
		return nil, fmt.Errorf("build log tail tool: %w", err)
	}

	temp := float32(0.0)
	return llmagent.New(llmagent.Config{
		Name:        "incident_analyst",
		Description: "Diagnoses production SLO burn using telemetry and log tools before proposing safe mitigations.",
		Model:       m,
		Instruction: "You are a Google Cloud reliability engineer. Always call lookup_service_slo first, " +
			"then tail_service_logs with window_minutes <= 60. Report exact figures from tool results without fabrication, " +
			"and recommend a safe, reversible mitigation.",
		Tools: []tool.Tool{sloTool, tailTool},
		GenerateContentConfig: &genai.GenerateContentConfig{
			Temperature: &temp,
		},
	})
}

func defaultDemoLogs() map[string][]string {
	return map[string][]string{
		"checkout-api": {
			"ERROR db_pool: connection acquisition timeout after 2000ms (active=25/25)",
			"ERROR http_503: upstream postgres pool exhausted on shard-02",
		},
	}
}

func newOfflineDemoModels() (model.LLM, model.LLM) {
	agentModel := mockllm.New("mock-gemini-2.5-flash",
		mockllm.ToolCallTurn("lookup_service_slo", map[string]any{
			"service":     "checkout-api",
			"environment": "prod",
		}),
		mockllm.ToolCallTurn("tail_service_logs", map[string]any{
			"service":        "checkout-api",
			"window_minutes": 15,
		}),
		mockllm.StreamTextTurn(
			"checkout-api (prod) is burning error budget: ",
			"availability is 99.12% with 4.5% budget remaining and p99 latency at 1840ms. ",
			"Logs show postgres connection pool exhaustion (active=25/25). ",
			"Mitigation: roll back the recent pool config change and shed non-critical retries.",
		),
	)
	judgeModel := mockllm.New("mock-judge-gemini-2.5-flash",
		mockllm.TextTurn(`{"grounded":{"probability":0.97},"remediation_quality":{"0":0.02,"1":0.08,"2":0.90},"triage_outcome":{"escalate_sev1":0.93,"monitor_sev2":0.06,"false_alarm":0.01}}`),
	)
	return agentModel, judgeModel
}

func main() {
	forceMock := flag.Bool("mock", false, "Use deterministic offline mock models even if GOOGLE_API_KEY is set")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	var agentModel, judgeModel model.LLM
	apiKey := strings.TrimSpace(os.Getenv("GOOGLE_API_KEY"))
	if *forceMock || apiKey == "" {
		agentModel, judgeModel = newOfflineDemoModels()
		fmt.Println("mode=offline-mock (set GOOGLE_API_KEY to run live against Gemini)")
	} else {
		var err error
		agentModel, err = gemini.NewModel(ctx, defaultModelName, &genai.ClientConfig{APIKey: apiKey})
		if err != nil {
			log.Fatalf("create agent gemini model: %v", err)
		}
		judgeModel = agentModel
		fmt.Printf("mode=live-gemini model=%s\n", defaultModelName)
	}

	ag, err := NewAnalystAgent(agentModel, DefaultSLOStore(), defaultDemoLogs())
	if err != nil {
		log.Fatalf("NewAnalystAgent: %v", err)
	}
	sessSvc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           defaultAppName,
		Agent:             ag,
		SessionService:    sessSvc,
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatalf("runner.New: %v", err)
	}

	clf, err := classifier.NewLLM(classifier.LLMConfig{Model: judgeModel})
	if err != nil {
		log.Fatalf("classifier.NewLLM: %v", err)
	}

	tc := EvalCase{
		ID:            "checkout-prod-slo-burn",
		Prompt:        "Check checkout-api in prod and tell me why p99 spiked.",
		ExpectedTools: []string{"lookup_service_slo", "tail_service_logs"},
		ExactOrder:    true,
		ArgChecks: map[string]ArgCheckFunc{
			"lookup_service_slo": func(args map[string]any) error {
				if env, _ := args["environment"].(string); env != "prod" {
					return fmt.Errorf("expected environment=prod, got %q", env)
				}
				return nil
			},
			"tail_service_logs": func(args map[string]any) error {
				w, ok := asInt(args["window_minutes"])
				if !ok || w <= 0 || w > 60 {
					return fmt.Errorf("window_minutes out of bounds: %v", args["window_minutes"])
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
	}

	res := EvaluateCase(ctx, r, sessSvc, defaultAppName, "ci-runner", "eval-session-1", tc)
	fmt.Printf("eval_case=%s passed=%t partials_streamed=%d partials_persisted=%d persisted_events=%d tools=%d\n",
		res.CaseID, res.Passed, res.Trajectory.PartialChunkCount, res.Trajectory.PersistedPartials,
		res.Trajectory.PersistedEventCount, len(res.Trajectory.ToolCalls))
	fmt.Printf("judge_scores: grounded_prob=%.2f quality_score=%.2f triage_outcome=%s\n",
		res.GroundedProb, res.QualityScore, res.OutcomeChoice)
	fmt.Printf("final_answer: %s\n", res.Trajectory.FinalResponse)
	if !res.Passed {
		log.Fatalf("eval failures: %v", res.Failures)
	}
}

func asInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), float64(int(n)) == n
	default:
		return 0, false
	}
}
