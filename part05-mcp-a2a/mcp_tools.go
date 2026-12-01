package main

import (
	"context"
	"fmt"
	"io"
	"maps"
	"sync"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/mcptoolset"
)

// SLOInput defines the input arguments for the lookup_slo MCP tool.
type SLOInput struct {
	Service string `json:"service" jsonschema:"production service name"`
}

// SLOOutput defines the structured output returned by lookup_slo.
type SLOOutput struct {
	Service         string  `json:"service" jsonschema:"queried service name"`
	AvailabilityPct float64 `json:"availability_pct" jsonschema:"30-day rolling availability percentage"`
	P99LatencyMs    int     `json:"p99_latency_ms" jsonschema:"99th percentile latency in milliseconds"`
	OwnerTeam       string  `json:"owner_team" jsonschema:"owning SRE rotation"`
}

// RunbookInput defines the input arguments for the get_runbook MCP tool.
type RunbookInput struct {
	AlertCode string `json:"alert_code" jsonschema:"alert identifier such as HIGH_P99"`
}

// RunbookOutput defines the structured output returned by get_runbook.
type RunbookOutput struct {
	AlertCode string   `json:"alert_code" jsonschema:"alert identifier"`
	Steps     []string `json:"steps" jsonschema:"ordered mitigation steps"`
}

// PurgeCacheInput defines a destructive admin tool that should be filtered out
// for read-only triage agents.
type PurgeCacheInput struct {
	Cluster string `json:"cluster" jsonschema:"target cache cluster"`
}

// PurgeCacheOutput defines the response for purge_cache.
type PurgeCacheOutput struct {
	Purged bool `json:"purged" jsonschema:"whether cache purge succeeded"`
}

// CatalogMCPServer wraps an in-process MCP server and records request _meta
// headers so tests can verify MetadataProvider propagation safely under -race.
type CatalogMCPServer struct {
	server *mcp.Server

	mu           sync.Mutex
	capturedMeta []map[string]any
}

// NewCatalogMCPServer builds an MCP server exposing read-only catalog tools
// (lookup_slo, get_runbook) alongside a privileged write tool (purge_cache).
func NewCatalogMCPServer() *CatalogMCPServer {
	s := &CatalogMCPServer{}
	srv := mcp.NewServer(&mcp.Implementation{
		Name:    "service-catalog-mcp",
		Version: "v1.0.0",
	}, nil)

	mcp.AddTool(srv, &mcp.Tool{
		Name:        "lookup_slo",
		Description: "Returns current 30-day availability and P99 latency SLO targets for a service.",
	}, s.handleLookupSLO)

	mcp.AddTool(srv, &mcp.Tool{
		Name:        "get_runbook",
		Description: "Returns verified mitigation steps for an operational alert code.",
	}, s.handleGetRunbook)

	mcp.AddTool(srv, &mcp.Tool{
		Name:        "purge_cache",
		Description: "Destructively flushes distributed cache clusters (privileged admin operation).",
	}, s.handlePurgeCache)

	s.server = srv
	return s
}

func (s *CatalogMCPServer) recordMeta(req *mcp.CallToolRequest) {
	if req == nil || req.Params == nil || len(req.Params.Meta) == 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.capturedMeta = append(s.capturedMeta, maps.Clone(req.Params.Meta))
}

// CapturedMeta returns a snapshot of all _meta maps observed across tool calls.
func (s *CatalogMCPServer) CapturedMeta() []map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]map[string]any, len(s.capturedMeta))
	for i, m := range s.capturedMeta {
		out[i] = maps.Clone(m)
	}
	return out
}

func (s *CatalogMCPServer) handleLookupSLO(_ context.Context, req *mcp.CallToolRequest, in SLOInput) (*mcp.CallToolResult, SLOOutput, error) {
	s.recordMeta(req)
	switch in.Service {
	case "payments-api":
		return nil, SLOOutput{
			Service:         in.Service,
			AvailabilityPct: 99.95,
			P99LatencyMs:    42,
			OwnerTeam:       "core-payments-sre",
		}, nil
	default:
		return nil, SLOOutput{
			Service:         in.Service,
			AvailabilityPct: 99.90,
			P99LatencyMs:    120,
			OwnerTeam:       "platform-oncall",
		}, nil
	}
}

func (s *CatalogMCPServer) handleGetRunbook(_ context.Context, req *mcp.CallToolRequest, in RunbookInput) (*mcp.CallToolResult, RunbookOutput, error) {
	s.recordMeta(req)
	return nil, RunbookOutput{
		AlertCode: in.AlertCode,
		Steps: []string{
			"1. Verify upstream Cloud Spanner CPU utilization and lock wait latency.",
			"2. Shift 25% traffic away from impacted zonal backend if P99 exceeds SLO.",
		},
	}, nil
}

func (s *CatalogMCPServer) handlePurgeCache(_ context.Context, req *mcp.CallToolRequest, in PurgeCacheInput) (*mcp.CallToolResult, PurgeCacheOutput, error) {
	s.recordMeta(req)
	return nil, PurgeCacheOutput{Purged: true}, nil
}

// ConnectInMemory connects the MCP server to an in-memory transport pair and
// returns the client-side mcp.Transport alongside the active *mcp.ServerSession.
func (s *CatalogMCPServer) ConnectInMemory(ctx context.Context) (mcp.Transport, *mcp.ServerSession, error) {
	clientTransport, serverTransport := mcp.NewInMemoryTransports()
	sess, err := s.server.Connect(ctx, serverTransport, nil)
	if err != nil {
		return nil, nil, fmt.Errorf("connect in-memory MCP server: %w", err)
	}
	return clientTransport, sess, nil
}

// NewFilteredCatalogToolset creates an MCP toolset over transport with a tool
// name prefix, request-scoped _meta forwarding, and a read-only allowlist filter.
// It returns both the filtered tool.Toolset and the underlying io.Closer so callers
// can reliably close the MCP connection when done.
func NewFilteredCatalogToolset(transport mcp.Transport, allowedExposedNames []string) (tool.Toolset, io.Closer, error) {
	if transport == nil {
		return nil, nil, fmt.Errorf("new filtered catalog toolset: transport must not be nil")
	}

	rawToolset, err := mcptoolset.New(mcptoolset.Config{
		Transport:      transport,
		ToolNamePrefix: "catalog",
		MetadataProvider: func(ctx agent.Context) (map[string]any, error) {
			tenant := "default"
			if val, err := ctx.ReadonlyState().Get("tenant_id"); err == nil {
				if str, ok := val.(string); ok && str != "" {
					tenant = str
				}
			}
			return map[string]any{
				"tenant_id":  tenant,
				"session_id": ctx.SessionID(),
			}, nil
		},
	})
	if err != nil {
		return nil, nil, fmt.Errorf("create mcptoolset: %w", err)
	}

	closer, ok := rawToolset.(io.Closer)
	if !ok {
		return nil, nil, fmt.Errorf("expected mcptoolset to implement io.Closer")
	}

	if len(allowedExposedNames) == 0 {
		return rawToolset, closer, nil
	}

	// tool.FilterToolset applies after ToolNamePrefix, so predicates see "<prefix>_<name>".
	// Keep the original rawToolset's io.Closer so the caller can close the session.
	filtered := tool.FilterToolset(rawToolset, tool.AllowedToolsPredicate(allowedExposedNames))
	return filtered, closer, nil
}
