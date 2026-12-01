package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// ServerConfig configures the Cloud Run HTTP + A2A agent server.
type ServerConfig struct {
	AppName        string
	BaseURL        string
	Model          model.LLM
	Stores         *Stores
	Logger         *slog.Logger
	MaxLLMCalls    int // 0 defaults to 500 in ADK; -1 means unlimited; set explicitly in prod.
	RequestTimeout time.Duration
}

// InvokeRequest is the JSON payload accepted by POST /v1/invoke.
type InvokeRequest struct {
	UserID    string `json:"user_id"`
	SessionID string `json:"session_id"`
	Prompt    string `json:"prompt"`
}

// InvokeResponse is the JSON payload returned by POST /v1/invoke.
type InvokeResponse struct {
	SessionID    string `json:"session_id"`
	InvocationID string `json:"invocation_id"`
	TraceID      string `json:"trace_id,omitempty"`
	Text         string `json:"text"`
}

// ServiceHealthArgs defines inputs for the check_service_health tool.
type ServiceHealthArgs struct {
	Service string `json:"service" jsonschema:"Service identifier to inspect"`
}

// ServiceHealthResult defines the structured output of check_service_health.
type ServiceHealthResult struct {
	Service   string `json:"service"`
	Healthy   bool   `json:"healthy"`
	Region    string `json:"region"`
	ErrorRate string `json:"error_rate"`
}

// AppServer exposes ADK over Cloud Run HTTP endpoints, A2A v2, and health probes.
type AppServer struct {
	Runner         *runner.Runner
	Handler        http.Handler
	Stores         *Stores
	Logger         *slog.Logger
	MaxLLMCalls    int
	RequestTimeout time.Duration
	ready          atomic.Bool
}

// NewProductionAgent constructs the root LLMAgent with bounded tools.
func NewProductionAgent(m model.LLM) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new production agent: model must not be nil")
	}
	healthTool, err := functiontool.New(functiontool.Config{
		Name:        "check_service_health",
		Description: "Inspect current Cloud Run service health and error rate.",
	}, func(_ agent.Context, args ServiceHealthArgs) (ServiceHealthResult, error) {
		if args.Service == "" {
			return ServiceHealthResult{}, fmt.Errorf("service must not be empty")
		}
		return ServiceHealthResult{
			Service:   args.Service,
			Healthy:   true,
			Region:    "us-central1",
			ErrorRate: "0.02%",
		}, nil
	})
	if err != nil {
		return nil, fmt.Errorf("build check_service_health tool: %w", err)
	}

	temp := float32(0.1)
	return llmagent.New(llmagent.Config{
		Name:        "cloudrun_ops_agent",
		Description: "Production Cloud Run reliability and service health assistant.",
		Model:       m,
		Instruction: "Answer service health inquiries using check_service_health and report verified metrics concisely.",
		Tools:       []tool.Tool{healthTool},
		GenerateContentConfig: &genai.GenerateContentConfig{
			Temperature: &temp,
		},
	})
}

// NewAppServer wires the ADK Runner, A2A v2 executor, health/readiness probes,
// and structured slog observability into an http.Handler ready for Cloud Run.
func NewAppServer(cfg ServerConfig) (*AppServer, error) {
	if cfg.AppName == "" {
		cfg.AppName = "cloudrun-ops-agent"
	}
	if cfg.BaseURL == "" {
		cfg.BaseURL = "http://localhost:8080"
	}
	if cfg.Stores == nil || cfg.Stores.SessionService == nil {
		return nil, fmt.Errorf("stores with SessionService are required")
	}
	if cfg.Logger == nil {
		cfg.Logger = NewLogger(nil, slog.LevelInfo)
	}
	if cfg.MaxLLMCalls == 0 {
		// Make the production call cap explicit rather than relying on ADK's
		// 500-call zero-value default. Pass -1 only when unlimited is intended.
		cfg.MaxLLMCalls = 25
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = 30 * time.Second
	}

	ag, err := NewProductionAgent(cfg.Model)
	if err != nil {
		return nil, err
	}

	auditPlugin, err := plugin.New(plugin.Config{
		Name: "structured_audit",
		OnEventCallback: func(ctx agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			if ev != nil && !ev.Partial {
				LogWithTrace(ctx, cfg.Logger, slog.LevelDebug, "adk_event_persisted",
					slog.String("author", ev.Author),
					slog.String("invocation_id", ev.InvocationID),
				)
			}
			return nil, nil
		},
	})
	if err != nil {
		return nil, fmt.Errorf("create audit plugin: %w", err)
	}

	runnerCfg := runner.Config{
		AppName:           cfg.AppName,
		Agent:             ag,
		SessionService:    cfg.Stores.SessionService,
		ArtifactService:   cfg.Stores.ArtifactService,
		AutoCreateSession: true,
		PluginConfig: runner.PluginConfig{
			Plugins: []*plugin.Plugin{auditPlugin},
		},
	}

	r, err := runner.New(runnerCfg)
	if err != nil {
		return nil, fmt.Errorf("runner.New: %w", err)
	}

	baseURL := strings.TrimRight(cfg.BaseURL, "/")
	agentCard := &a2a.AgentCard{
		Name:        ag.Name(),
		Description: ag.Description(),
		SupportedInterfaces: []*a2a.AgentInterface{
			a2a.NewAgentInterface(baseURL+"/a2a/invoke", a2a.TransportProtocolJSONRPC),
		},
		Version:            "1.0.0",
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
		Skills:             adka2a.BuildAgentSkills(ag),
		Capabilities:       a2a.AgentCapabilities{Streaming: true},
	}

	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runnerCfg,
		RunConfig: agent.RunConfig{
			MaxLLMCalls: cfg.MaxLLMCalls,
		},
	})

	srv := &AppServer{
		Runner:         r,
		Stores:         cfg.Stores,
		Logger:         cfg.Logger,
		MaxLLMCalls:    cfg.MaxLLMCalls,
		RequestTimeout: cfg.RequestTimeout,
	}
	srv.ready.Store(true)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", srv.handleHealthz)
	mux.HandleFunc("GET /readyz", srv.handleReadyz)
	mux.HandleFunc("POST /v1/invoke", srv.handleInvoke)
	mux.Handle(a2asrv.WellKnownAgentCardPath, a2asrv.NewStaticAgentCardHandler(agentCard))
	mux.Handle("/a2a/invoke", a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))

	srv.Handler = srv.withTracing(mux)
	return srv, nil
}

// SetReady toggles the /readyz probe state (used during Cloud Run SIGTERM drain).
func (s *AppServer) SetReady(ready bool) {
	s.ready.Store(ready)
}

func (s *AppServer) withTracing(next http.Handler) http.Handler {
	tracer := otel.Tracer("part08-cloudrun-http")
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx, span := tracer.Start(r.Context(), r.Method+" "+r.URL.Path,
			trace.WithAttributes(attribute.String("http.request.method", r.Method)),
		)
		defer span.End()
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

func (s *AppServer) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *AppServer) handleReadyz(w http.ResponseWriter, r *http.Request) {
	if !s.ready.Load() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "draining"})
		return
	}
	if s.Stores.DB != nil {
		pingCtx, cancel := context.WithTimeout(r.Context(), time.Second)
		defer cancel()
		if err := s.Stores.DB.PingContext(pingCtx); err != nil {
			LogWithTrace(r.Context(), s.Logger, slog.LevelError, "readiness_db_ping_failed", slog.Any("error", err))
			writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "db_unavailable"})
			return
		}
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
}

func (s *AppServer) handleInvoke(w http.ResponseWriter, r *http.Request) {
	var req InvokeRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON request body"})
		return
	}
	if strings.TrimSpace(req.Prompt) == "" {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "prompt is required"})
		return
	}
	if req.UserID == "" {
		req.UserID = "anonymous"
	}
	if req.SessionID == "" {
		req.SessionID = fmt.Sprintf("sess-%d", time.Now().UnixNano())
	}

	ctx, cancel := context.WithTimeout(r.Context(), s.RequestTimeout)
	defer cancel()

	userMsg := genai.NewContentFromText(req.Prompt, genai.RoleUser)
	runCfg := agent.RunConfig{
		StreamingMode: agent.StreamingModeNone,
		MaxLLMCalls:   s.MaxLLMCalls,
	}

	var finalText strings.Builder
	var invocationID string
	for ev, err := range s.Runner.Run(ctx, req.UserID, req.SessionID, userMsg, runCfg) {
		if err != nil {
			status := http.StatusInternalServerError
			if errors.Is(err, agent.ErrLLMCallsLimitExceeded) {
				status = http.StatusTooManyRequests
			}
			LogWithTrace(ctx, s.Logger, slog.LevelError, "invoke_failed",
				slog.String("session_id", req.SessionID),
				slog.Any("error", err),
			)
			writeJSON(w, status, map[string]string{"error": err.Error()})
			return
		}
		if ev == nil {
			continue
		}
		if ev.InvocationID != "" {
			invocationID = ev.InvocationID
		}
		if ev.IsFinalResponse() && ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p != nil && p.Text != "" && !p.Thought {
					finalText.WriteString(p.Text)
				}
			}
		}
	}

	var traceID string
	if sc := trace.SpanContextFromContext(ctx); sc.IsValid() {
		traceID = sc.TraceID().String()
	}

	LogWithTrace(ctx, s.Logger, slog.LevelInfo, "invoke_completed",
		slog.String("session_id", req.SessionID),
		slog.String("invocation_id", invocationID),
	)

	writeJSON(w, http.StatusOK, InvokeResponse{
		SessionID:    req.SessionID,
		InvocationID: invocationID,
		TraceID:      traceID,
		Text:         finalText.String(),
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
