package main

import (
	"context"
	"fmt"
	"io"
	"log/slog"
	"os"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/stdout/stdouttrace"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"

	"google.golang.org/adk/v2/telemetry"
)

// TelemetryConfig controls OpenTelemetry initialization for local tests,
// OTLP sidecars/collectors, or direct Google Cloud Trace/Monitoring export.
type TelemetryConfig struct {
	ServiceName       string
	ServiceVersion    string
	Environment       string
	OtelToCloud       bool
	GCPProjectID      string
	StdoutWriter      io.Writer
	ExtraSpanProc     sdktrace.SpanProcessor
}

// InitTelemetry configures ADK's OpenTelemetry providers (GenAI semconv v1.44.0
// by default) and registers them as the global OTel providers.
func InitTelemetry(ctx context.Context, cfg TelemetryConfig) (*telemetry.Providers, error) {
	if cfg.ServiceName == "" {
		cfg.ServiceName = "adk-incident-service"
	}
	if cfg.ServiceVersion == "" {
		cfg.ServiceVersion = "1.0.0"
	}
	if cfg.Environment == "" {
		cfg.Environment = "dev"
	}

	res, err := resource.New(ctx, resource.WithAttributes(
		semconv.ServiceNameKey.String(cfg.ServiceName),
		semconv.ServiceVersionKey.String(cfg.ServiceVersion),
		attribute.String("deployment.environment.name", cfg.Environment),
	))
	if err != nil {
		return nil, fmt.Errorf("create otel resource: %w", err)
	}

	opts := []telemetry.Option{
		telemetry.WithResource(res),
	}

	if cfg.StdoutWriter != nil {
		exp, err := stdouttrace.New(stdouttrace.WithWriter(cfg.StdoutWriter))
		if err != nil {
			return nil, fmt.Errorf("create stdouttrace exporter: %w", err)
		}
		opts = append(opts, telemetry.WithSpanProcessors(sdktrace.NewSimpleSpanProcessor(exp)))
	}
	if cfg.ExtraSpanProc != nil {
		opts = append(opts, telemetry.WithSpanProcessors(cfg.ExtraSpanProc))
	}
	if cfg.OtelToCloud {
		opts = append(opts, telemetry.WithOtelToCloud(true))
		if cfg.GCPProjectID != "" {
			opts = append(opts,
				telemetry.WithGcpResourceProject(cfg.GCPProjectID),
				telemetry.WithGcpQuotaProject(cfg.GCPProjectID),
			)
		}
	}

	providers, err := telemetry.New(ctx, opts...)
	if err != nil {
		return nil, fmt.Errorf("telemetry.New: %w", err)
	}
	providers.SetGlobalOtelProviders()
	return providers, nil
}

// NewLogger creates a Cloud-Logging-compatible JSON slog.Logger.
func NewLogger(w io.Writer, level slog.Level) *slog.Logger {
	if w == nil {
		w = os.Stdout
	}
	handler := slog.NewJSONHandler(w, &slog.HandlerOptions{
		Level: level,
		ReplaceAttr: func(_ []string, a slog.Attr) slog.Attr {
			// Map slog's standard keys to Cloud Logging severity/message fields.
			switch a.Key {
			case slog.LevelKey:
				a.Key = "severity"
			case slog.MessageKey:
				a.Key = "message"
			}
			return a
		},
	})
	return slog.New(handler)
}

// LogWithTrace emits a structured log record enriched with the active OTel
// trace_id and span_id when present in ctx.
func LogWithTrace(ctx context.Context, logger *slog.Logger, level slog.Level, msg string, attrs ...slog.Attr) {
	if logger == nil {
		return
	}
	sc := trace.SpanContextFromContext(ctx)
	if sc.IsValid() {
		attrs = append(attrs,
			slog.String("trace_id", sc.TraceID().String()),
			slog.String("span_id", sc.SpanID().String()),
		)
	}
	logger.LogAttrs(ctx, level, msg, attrs...)
}
