// Package main implements Part 2 of the "Google ADK in Go (v2.8.0)" series:
// type-safe functiontool.New, jsonschema contracts, unified agent.Context
// inside tool handlers, built-in geminitool.GoogleSearch, recoverable vs fatal
// tool errors, and OutputKey + OutputSchema structured JSON output.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"
	"os/signal"
	"slices"
	"strings"
	"syscall"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/geminitool"
)

const (
	defaultAppName   = "release-diagnostics-agent"
	defaultModelName = "gemini-2.5-flash"
	outputStateKey   = "triage_report"
)

// ErrCredentialsRevoked represents an unrecoverable infrastructure error
// that should abort the invocation rather than letting the model retry.
var ErrCredentialsRevoked = errors.New("telemetry credentials revoked")

// ServiceHealthArgs defines the struct input contract for check_service_health.
// functiontool.New requires TArgs to be a struct or map (or pointer to one).
type ServiceHealthArgs struct {
	Service     string `json:"service" jsonschema:"Canonical Cloud Run or GKE service name (e.g. checkout-api)"`
	Environment string `json:"environment" jsonschema:"Target deployment environment: prod, staging, or dev"`
}

// ServiceHealthResult is the typed output returned to the model.
// Embedding explicit error metadata allows model-recoverable failures without
// breaking the tool's response contract.
type ServiceHealthResult struct {
	Status         string  `json:"status" jsonschema:"ok or error"`
	Service        string  `json:"service"`
	Environment    string  `json:"environment"`
	ErrorRatePct   float64 `json:"error_rate_pct,omitempty"`
	P99LatencyMs   int     `json:"p99_latency_ms,omitempty"`
	CheckSequence  int     `json:"check_sequence,omitempty"`
	FunctionCallID string  `json:"function_call_id,omitempty"`
	ErrorCode      string  `json:"error_code,omitempty"`
	Retryable      bool    `json:"retryable,omitempty"`
	RecoveryHint   string  `json:"recovery_hint,omitempty"`
}

// TriageReport is the structured JSON contract enforced by the agent's OutputSchema
// and persisted into session state under outputStateKey ("triage_report").
type TriageReport struct {
	Service        string `json:"service"`
	Severity       string `json:"severity"`
	RootCauseHint  string `json:"root_cause_hint"`
	RecommendedCmd string `json:"recommended_cmd"`
}

// NewServiceHealthTool constructs the type-safe functiontool using
// jsonschema.For[ServiceHealthResult] to enforce the response schema and
// unified agent.Context to read/write session state inside the handler.
func NewServiceHealthTool() (tool.Tool, error) {
	outSchema, err := jsonschema.For[ServiceHealthResult](nil)
	if err != nil {
		return nil, fmt.Errorf("build output jsonschema: %w", err)
	}

	return functiontool.New(functiontool.Config{
		Name:         "check_service_health",
		Description:  "Queries live p99 latency and 5xx error rates for a microservice in prod, staging, or dev.",
		OutputSchema: outSchema,
	}, checkServiceHealthHandler)
}

func checkServiceHealthHandler(ctx agent.Context, args ServiceHealthArgs) (ServiceHealthResult, error) {
	// Fatal Go error path: returned as an error and intercepted by
	// OnToolErrorCallbacks to halt the agent loop immediately.
	if args.Service == "revoked-auth-service" {
		return ServiceHealthResult{}, ErrCredentialsRevoked
	}

	// Standard Go error path: ADK wraps unhandled non-panic errors into
	// {"error": err.Error()} so the model sees the failure text.
	if args.Service == "telemetry-timeout" {
		return ServiceHealthResult{}, errors.New("metrics backend timed out after 2s")
	}

	// Model-recoverable structured error payload: return nil Go error with
	// structured error_code + recovery_hint so the LLM can self-correct.
	validEnvs := []string{"prod", "staging", "dev"}
	if !slices.Contains(validEnvs, args.Environment) {
		return ServiceHealthResult{
			Status:       "error",
			Service:      args.Service,
			Environment:  args.Environment,
			ErrorCode:    "INVALID_ENVIRONMENT",
			Retryable:    true,
			RecoveryHint: "environment must be one of: prod, staging, dev",
		}, nil
	}

	// Unified agent.Context gives tool handlers direct access to session state,
	// invocation metadata, and the active FunctionCallID.
	count := 0
	if raw, err := ctx.State().Get("temp:health_checks"); err == nil {
		if n, ok := raw.(int); ok {
			count = n
		}
	}
	count++
	if err := ctx.State().Set("temp:health_checks", count); err != nil {
		return ServiceHealthResult{}, fmt.Errorf("update temp:health_checks: %w", err)
	}
	if err := ctx.State().Set("last_checked_service", args.Service); err != nil {
		return ServiceHealthResult{}, fmt.Errorf("update last_checked_service: %w", err)
	}

	return ServiceHealthResult{
		Status:         "ok",
		Service:        args.Service,
		Environment:    args.Environment,
		ErrorRatePct:   4.8,
		P99LatencyMs:   1840,
		CheckSequence:  count,
		FunctionCallID: ctx.FunctionCallID(),
	}, nil
}

// TriageReportSchema builds the *genai.Schema consumed by llmagent.Config.OutputSchema.
func TriageReportSchema() *genai.Schema {
	return &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"service":         {Type: genai.TypeString, Description: "Checked service name"},
			"severity":        {Type: genai.TypeString, Description: "SEV1, SEV2, or SEV3"},
			"root_cause_hint": {Type: genai.TypeString, Description: "Concise diagnostic summary"},
			"recommended_cmd": {Type: genai.TypeString, Description: "Single safe diagnostic or rollback command"},
		},
		Required: []string{"service", "severity", "root_cause_hint", "recommended_cmd"},
	}
}

// NewDiagnosticsAgent builds an LlmAgent equipped with check_service_health,
// an OnToolErrorCallback that halts on ErrCredentialsRevoked, and typed
// OutputSchema + OutputKey persistence.
func NewDiagnosticsAgent(m model.LLM) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new diagnostics agent: model must not be nil")
	}

	healthTool, err := NewServiceHealthTool()
	if err != nil {
		return nil, err
	}

	return llmagent.New(llmagent.Config{
		Name:         "release_diagnostics",
		Description:  "Diagnoses service health regressions and outputs a structured TriageReport.",
		Model:        m,
		Instruction:  "Use check_service_health to inspect the service before emitting your final TriageReport.",
		Tools:        []tool.Tool{healthTool},
		OutputKey:    outputStateKey,
		OutputSchema: TriageReportSchema(),
		OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
			func(ctx agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error) {
				if errors.Is(err, ErrCredentialsRevoked) {
					// Short-circuit the agent loop on fatal auth errors instead
					// of asking the LLM to summarize or retry.
					ctx.Actions().SkipSummarization = true
					_ = ctx.State().Set("fatal_error", err.Error())
					return map[string]any{
						"fatal": true,
						"error": err.Error(),
						"tool":  t.Name(),
					}, nil
				}
				return nil, nil
			},
		},
	})
}

// NewSearchGroundedAgent demonstrates Gemini's built-in Google Search grounding tool.
// Note: geminitool.GoogleSearch requires a Gemini model name (e.g. "gemini-2.5-flash").
func NewSearchGroundedAgent(m model.LLM) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new search grounded agent: model must not be nil")
	}
	return llmagent.New(llmagent.Config{
		Name:        "cve_researcher",
		Description: "Researches public Cloud Run and Go runtime CVEs using Google Search grounding.",
		Model:       m,
		Instruction: "Search for the latest verified advisory and summarize mitigations concisely.",
		Tools:       []tool.Tool{geminitool.GoogleSearch{}},
	})
}

// RunDiagnostics executes one turn against the diagnostics agent and decodes
// the structured TriageReport persisted via OutputKey when available.
func RunDiagnostics(ctx context.Context, ag agent.Agent, prompt string) (TriageReport, string, session.Session, error) {
	sessSvc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           defaultAppName,
		Agent:             ag,
		SessionService:    sessSvc,
		AutoCreateSession: true,
	})
	if err != nil {
		return TriageReport{}, "", nil, fmt.Errorf("create runner: %w", err)
	}

	var finalText strings.Builder
	for ev, err := range r.Run(ctx, "oncall", "diag-1", genai.NewContentFromText(prompt, genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			return TriageReport{}, "", nil, fmt.Errorf("runner error: %w", err)
		}
		if ev != nil && ev.IsFinalResponse() && ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p != nil && p.Text != "" && !p.Thought {
					finalText.WriteString(p.Text)
				}
			}
		}
	}

	got, err := sessSvc.Get(ctx, &session.GetRequest{
		AppName:   defaultAppName,
		UserID:    "oncall",
		SessionID: "diag-1",
	})
	if err != nil {
		return TriageReport{}, finalText.String(), nil, fmt.Errorf("get session: %w", err)
	}

	var report TriageReport
	if raw, err := got.Session.State().Get(outputStateKey); err == nil {
		if jsonStr, ok := raw.(string); ok && jsonStr != "" {
			if err := json.Unmarshal([]byte(jsonStr), &report); err != nil {
				return TriageReport{}, finalText.String(), got.Session, fmt.Errorf("decode %s: %w", outputStateKey, err)
			}
		}
	}

	return report, finalText.String(), got.Session, nil
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	apiKey := os.Getenv("GOOGLE_API_KEY")
	if apiKey == "" {
		log.Fatal("GOOGLE_API_KEY must be set to run with live Gemini")
	}

	modelName := os.Getenv("GEMINI_MODEL")
	if modelName == "" {
		modelName = defaultModelName
	}

	llm, err := gemini.NewModel(ctx, modelName, &genai.ClientConfig{
		APIKey: apiKey,
	})
	if err != nil {
		log.Fatalf("create gemini model: %v", err)
	}

	diagAgent, err := NewDiagnosticsAgent(llm)
	if err != nil {
		log.Fatalf("create diagnostics agent: %v", err)
	}

	if len(os.Args) == 1 {
		report, raw, _, err := RunDiagnostics(ctx, diagAgent, "Check checkout-api in prod and produce a triage report.")
		if err != nil {
			log.Fatalf("run diagnostics: %v", err)
		}
		fmt.Printf("Report: %+v\nRaw JSON: %s\n", report, raw)
		return
	}

	l := full.NewLauncher()
	if err := l.Execute(ctx, &launcher.Config{
		AgentLoader: agent.NewSingleLoader(diagAgent),
	}, os.Args[1:]); err != nil {
		log.Fatalf("launcher failed: %v", err)
	}
}
