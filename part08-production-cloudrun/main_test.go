package main

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
)

func doRequest(h http.Handler, method, target, body string) *httptest.ResponseRecorder {
	var bodyReader *strings.Reader
	if body != "" {
		bodyReader = strings.NewReader(body)
	} else {
		bodyReader = strings.NewReader("")
	}
	req := httptest.NewRequest(method, target, bodyReader)
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestTelemetry_GenAISpansAndStdoutTrace(t *testing.T) {
	ctx := t.Context()
	var stdoutBuf bytes.Buffer
	memExporter := tracetest.NewInMemoryExporter()

	providers, err := InitTelemetry(ctx, TelemetryConfig{
		ServiceName:    "test-cloudrun-agent",
		ServiceVersion: "1.2.3",
		Environment:    "test",
		StdoutWriter:   &stdoutBuf,
		ExtraSpanProc:  sdktrace.NewSimpleSpanProcessor(memExporter),
	})
	if err != nil {
		t.Fatalf("InitTelemetry() error = %v", err)
	}
	t.Cleanup(func() {
		_ = providers.Shutdown(ctx)
	})

	stores, err := NewStores(ctx, StoreConfig{SessionBackend: "memory"})
	if err != nil {
		t.Fatalf("NewStores() error = %v", err)
	}
	defer func() { _ = stores.Close() }()

	m := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("check_service_health", map[string]any{"service": "checkout-api"}),
		mockllm.TextTurn("checkout-api is healthy."),
	)

	var logBuf bytes.Buffer
	appSrv, err := NewAppServer(ServerConfig{
		AppName: "test-cloudrun-agent",
		Model:   m,
		Stores:  stores,
		Logger:  NewLogger(&logBuf, slog.LevelInfo),
	})
	if err != nil {
		t.Fatalf("NewAppServer() error = %v", err)
	}

	rec := doRequest(appSrv.Handler, http.MethodPost, "/v1/invoke", `{"user_id":"u1","session_id":"s1","prompt":"check checkout-api"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body=%s", rec.Code, rec.Body.String())
	}

	if err := providers.TracerProvider.ForceFlush(ctx); err != nil {
		t.Fatalf("ForceFlush() error = %v", err)
	}

	spans := memExporter.GetSpans()
	if len(spans) == 0 {
		t.Fatal("expected recorded OTel spans, got 0")
	}
	var sawGenerate, sawTool bool
	for _, s := range spans {
		if strings.HasPrefix(s.Name, "generate_content") {
			sawGenerate = true
		}
		if strings.HasPrefix(s.Name, "execute_tool") {
			sawTool = true
		}
	}
	if !sawGenerate || !sawTool {
		t.Errorf("expected generate_content (%t) and execute_tool (%t) spans", sawGenerate, sawTool)
	}
	if stdoutBuf.Len() == 0 {
		t.Error("expected stdouttrace output to be non-empty")
	}
	if !strings.Contains(logBuf.String(), `"trace_id"`) {
		t.Errorf("expected structured slog JSON to include trace_id, got: %s", logBuf.String())
	}
}

func TestStores_SQLiteDatabaseAutoMigrateAndPool(t *testing.T) {
	ctx := t.Context()
	stores, err := NewStores(ctx, StoreConfig{
		SessionBackend:  "sqlite",
		SQLiteDSN:       "file:part08_sqlite_test?mode=memory&cache=shared",
		MaxOpenConns:    4,
		MaxIdleConns:    2,
		ConnMaxLifetime: 5 * time.Minute,
	})
	if err != nil {
		t.Fatalf("NewStores(sqlite) error = %v", err)
	}
	defer func() { _ = stores.Close() }()

	if stores.DB == nil {
		t.Fatal("expected non-nil sql.DB for sqlite backend")
	}
	if err := stores.DB.PingContext(ctx); err != nil {
		t.Fatalf("DB.PingContext() error = %v", err)
	}

	ag1, err := NewProductionAgent(mockllm.New("mock-1", mockllm.TextTurn("Turn 1 acknowledged.")))
	if err != nil {
		t.Fatalf("NewProductionAgent() error = %v", err)
	}
	r1, err := runner.New(runner.Config{
		AppName:           "sqlite-app",
		Agent:             ag1,
		SessionService:    stores.SessionService,
		ArtifactService:   stores.ArtifactService,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("runner.New(1) error = %v", err)
	}
	for _, runErr := range r1.Run(ctx, "sre-1", "inc-99", genai.NewContentFromText("First ping", genai.RoleUser), agent.RunConfig{MaxLLMCalls: 5}) {
		if runErr != nil {
			t.Fatalf("r1.Run() error = %v", runErr)
		}
	}

	// Simulate a second Cloud Run instance reading the same durable session store.
	m2 := mockllm.New("mock-2", mockllm.TextTurn("Turn 2 saw prior context."))
	ag2, err := NewProductionAgent(m2)
	if err != nil {
		t.Fatalf("NewProductionAgent(2) error = %v", err)
	}
	r2, err := runner.New(runner.Config{
		AppName:           "sqlite-app",
		Agent:             ag2,
		SessionService:    stores.SessionService,
		ArtifactService:   stores.ArtifactService,
		AutoCreateSession: false,
	})
	if err != nil {
		t.Fatalf("runner.New(2) error = %v", err)
	}
	for _, runErr := range r2.Run(ctx, "sre-1", "inc-99", genai.NewContentFromText("Follow-up", genai.RoleUser), agent.RunConfig{MaxLLMCalls: 5}) {
		if runErr != nil {
			t.Fatalf("r2.Run() error = %v", runErr)
		}
	}

	lastReq := m2.LastRequest()
	if lastReq == nil || len(lastReq.Contents) < 3 {
		t.Fatalf("expected persisted history across runners (>=3 contents), got %d", len(lastReq.Contents))
	}
}

func TestServer_HealthReadyInvokeA2AAndShutdown(t *testing.T) {
	ctx := t.Context()
	stores, err := NewStores(ctx, StoreConfig{SessionBackend: "memory"})
	if err != nil {
		t.Fatalf("NewStores() error = %v", err)
	}
	defer func() { _ = stores.Close() }()

	m := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("check_service_health", map[string]any{"service": "orders-api"}),
		mockllm.TextTurn("orders-api is healthy in us-central1."),
	)
	appSrv, err := NewAppServer(ServerConfig{
		AppName: "orders-ops",
		BaseURL: "https://orders-ops.example.run.app",
		Model:   m,
		Stores:  stores,
	})
	if err != nil {
		t.Fatalf("NewAppServer() error = %v", err)
	}

	// 1. Liveness and readiness probes.
	if rec := doRequest(appSrv.Handler, http.MethodGet, "/healthz", ""); rec.Code != http.StatusOK {
		t.Fatalf("GET /healthz status = %d, want 200", rec.Code)
	}
	if rec := doRequest(appSrv.Handler, http.MethodGet, "/readyz", ""); rec.Code != http.StatusOK {
		t.Fatalf("GET /readyz status = %d, want 200", rec.Code)
	}

	// Simulate SIGTERM readiness drain before HTTP shutdown.
	appSrv.SetReady(false)
	if rec := doRequest(appSrv.Handler, http.MethodGet, "/readyz", ""); rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("GET /readyz while draining = %d, want 503", rec.Code)
	}
	appSrv.SetReady(true)

	// 2. HTTP invoke endpoint.
	rec := doRequest(appSrv.Handler, http.MethodPost, "/v1/invoke", `{"user_id":"alice","session_id":"s-100","prompt":"check orders-api"}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /v1/invoke status = %d, want 200", rec.Code)
	}
	var out InvokeResponse
	if err := json.NewDecoder(rec.Body).Decode(&out); err != nil {
		t.Fatalf("decode InvokeResponse: %v", err)
	}
	if !strings.Contains(out.Text, "orders-api is healthy") {
		t.Errorf("InvokeResponse.Text = %q, want orders-api is healthy", out.Text)
	}

	// 3. A2A AgentCard endpoint.
	cardRec := doRequest(appSrv.Handler, http.MethodGet, "/.well-known/agent-card.json", "")
	if cardRec.Code != http.StatusOK {
		t.Fatalf("agent card status = %d, want 200", cardRec.Code)
	}
	var card a2a.AgentCard
	if err := json.NewDecoder(cardRec.Body).Decode(&card); err != nil {
		t.Fatalf("decode AgentCard: %v", err)
	}
	if card.Name != "cloudrun_ops_agent" {
		t.Errorf("AgentCard.Name = %q, want cloudrun_ops_agent", card.Name)
	}
}

func TestRunConfig_MaxLLMCallsBudgetEnforced(t *testing.T) {
	ctx := t.Context()
	stores, err := NewStores(ctx, StoreConfig{SessionBackend: "memory"})
	if err != nil {
		t.Fatalf("NewStores() error = %v", err)
	}
	defer func() { _ = stores.Close() }()

	// Script 5 consecutive tool calls, exceeding MaxLLMCalls: 2.
	loopModel := mockllm.New("loop-gemini",
		mockllm.ToolCallTurn("check_service_health", map[string]any{"service": "a"}),
		mockllm.ToolCallTurn("check_service_health", map[string]any{"service": "a"}),
		mockllm.ToolCallTurn("check_service_health", map[string]any{"service": "a"}),
		mockllm.ToolCallTurn("check_service_health", map[string]any{"service": "a"}),
		mockllm.TextTurn("unreachable"),
	)

	appSrv, err := NewAppServer(ServerConfig{
		AppName:     "budget-test",
		Model:       loopModel,
		Stores:      stores,
		MaxLLMCalls: 2,
	})
	if err != nil {
		t.Fatalf("NewAppServer() error = %v", err)
	}

	rec := doRequest(appSrv.Handler, http.MethodPost, "/v1/invoke", `{"user_id":"u1","session_id":"s-cap","prompt":"loop"}`)
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("status = %d, want 429 Too Many Requests when MaxLLMCalls exceeded; body=%s", rec.Code, rec.Body.String())
	}
	if loopModel.CallCount() != 2 {
		t.Errorf("model CallCount = %d, want 2", loopModel.CallCount())
	}
}
