// Package main implements Part 8 of the "Google ADK in Go (v2.8.0)" series:
// a production-hardened Cloud Run server combining ADK OpenTelemetry
// (GenAI semconv v1.44.0), structured slog, durable session/artifact stores,
// MaxLLMCalls budgets, A2A v2 + HTTP endpoints, health/readiness probes,
// and signal.NotifyContext graceful shutdown.
package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"google.golang.org/genai"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	logger := NewLogger(os.Stdout, slog.LevelInfo)

	otelCfg := TelemetryConfig{
		ServiceName:    envOr("SERVICE_NAME", "adk-cloudrun-agent"),
		ServiceVersion: envOr("SERVICE_VERSION", "1.0.0"),
		Environment:    envOr("ENVIRONMENT", "prod"),
		OtelToCloud:    os.Getenv("OTEL_TO_CLOUD") == "true",
		GCPProjectID:   os.Getenv("GOOGLE_CLOUD_PROJECT"),
	}
	if os.Getenv("OTEL_STDOUT") == "true" {
		otelCfg.StdoutWriter = os.Stdout
	}
	providers, err := InitTelemetry(ctx, otelCfg)
	if err != nil {
		logger.Error("telemetry init failed", slog.Any("error", err))
		os.Exit(1)
	}

	stores, err := NewStores(ctx, StoreConfig{
		SessionBackend:  envOr("SESSION_BACKEND", "memory"),
		SQLiteDSN:       envOr("SQLITE_DSN", "file:adk_sessions.db?cache=shared"),
		MaxOpenConns:    envInt("DB_MAX_OPEN_CONNS", 10),
		MaxIdleConns:    envInt("DB_MAX_IDLE_CONNS", 5),
		ConnMaxLifetime: 30 * time.Minute,
		VertexProject:   os.Getenv("GOOGLE_CLOUD_PROJECT"),
		VertexLocation:  envOr("VERTEX_LOCATION", "us-central1"),
		ReasoningEngine: os.Getenv("VERTEX_REASONING_ENGINE"),
		ArtifactBucket:  os.Getenv("ARTIFACT_BUCKET"),
	})
	if err != nil {
		logger.Error("store init failed", slog.Any("error", err))
		os.Exit(1)
	}
	defer func() {
		if closeErr := stores.Close(); closeErr != nil {
			logger.Error("store close failed", slog.Any("error", closeErr))
		}
	}()

	var m model.LLM
	if apiKey := strings.TrimSpace(os.Getenv("GOOGLE_API_KEY")); apiKey != "" {
		m, err = gemini.NewModel(ctx, envOr("GEMINI_MODEL", "gemini-2.5-flash"), &genai.ClientConfig{APIKey: apiKey})
		if err != nil {
			logger.Error("gemini model init failed", slog.Any("error", err))
			os.Exit(1)
		}
	} else {
		m = mockllm.New("mock-gemini-2.5-flash",
			mockllm.ToolCallTurn("check_service_health", map[string]any{"service": "checkout-api"}),
			mockllm.TextTurn("checkout-api is healthy in us-central1 with 0.02% error rate."),
		)
		logger.Info("using offline mock model (set GOOGLE_API_KEY for live Gemini)")
	}

	port := envOr("PORT", "8080")
	appSrv, err := NewAppServer(ServerConfig{
		AppName:        otelCfg.ServiceName,
		BaseURL:        envOr("BASE_URL", "http://localhost:"+port),
		Model:          m,
		Stores:         stores,
		Logger:         logger,
		MaxLLMCalls:    envInt("MAX_LLM_CALLS", 25),
		RequestTimeout: 30 * time.Second,
	})
	if err != nil {
		logger.Error("app server init failed", slog.Any("error", err))
		os.Exit(1)
	}

	httpSrv := &http.Server{
		Addr:              ":" + port,
		Handler:           appSrv.Handler,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		logger.Info("server listening", slog.String("addr", httpSrv.Addr))
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case <-ctx.Done():
		logger.Info("shutdown signal received; draining traffic")
	case srvErr := <-errCh:
		if srvErr != nil {
			logger.Error("http server error", slog.Any("error", srvErr))
		}
	}

	appSrv.SetReady(false)
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	if err := httpSrv.Shutdown(shutdownCtx); err != nil {
		logger.Error("http shutdown failed", slog.Any("error", err))
	}
	if err := providers.Shutdown(shutdownCtx); err != nil {
		logger.Error("telemetry shutdown failed", slog.Any("error", err))
	}
	logger.Info("shutdown complete")
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func envInt(key string, fallback int) int {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return fallback
}
