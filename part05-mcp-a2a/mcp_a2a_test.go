package main

import (
	"errors"
	"iter"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
)

func TestMCPToolsetInMemoryFilterMetadataAndClose(t *testing.T) {
	ctx := t.Context()

	mcpServer := NewCatalogMCPServer()
	clientTransport, serverSess, err := mcpServer.ConnectInMemory(ctx)
	if err != nil {
		t.Fatalf("ConnectInMemory: %v", err)
	}
	defer func() { _ = serverSess.Close() }()

	// Expose only read-only tools after ToolNamePrefix ("catalog_") is applied.
	filteredToolset, mcpCloser, err := NewFilteredCatalogToolset(
		clientTransport,
		[]string{"catalog_lookup_slo", "catalog_get_runbook"},
	)
	if err != nil {
		t.Fatalf("NewFilteredCatalogToolset: %v", err)
	}

	mockModel := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("catalog_lookup_slo", map[string]any{"service": "payments-api"}),
		mockllm.TextTurn("payments-api SLO is 99.95% availability and 42ms P99."),
	)

	ag, err := NewSpecialistAgent(mockModel, filteredToolset)
	if err != nil {
		t.Fatalf("NewSpecialistAgent: %v", err)
	}

	r, err := runner.NewInMemory("mcp-test", ag)
	if err != nil {
		t.Fatalf("runner.NewInMemory: %v", err)
	}

	var toolResponse map[string]any
	var finalText string
	for ev, err := range r.Run(
		ctx,
		"sre-1",
		"sess-mcp-1",
		genai.NewContentFromText("Check SLO for payments-api", genai.RoleUser),
		agent.RunConfig{},
		runner.WithStateDelta(map[string]any{"tenant_id": "prod-payments"}),
	) {
		if err != nil {
			t.Fatalf("r.Run error: %v", err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "catalog_lookup_slo" {
				toolResponse = p.FunctionResponse.Response
			}
			if p.Text != "" && !ev.Partial {
				finalText = p.Text
			}
		}
	}

	if !strings.Contains(finalText, "99.95%") {
		t.Fatalf("unexpected final text: %q", finalText)
	}
	if toolResponse == nil {
		t.Fatalf("expected catalog_lookup_slo FunctionResponse event")
	}

	// Verify tool filtering: catalog_lookup_slo & catalog_get_runbook exposed,
	// catalog_purge_cache excluded from LLM request declarations.
	reqs := mockModel.Requests()
	if len(reqs) < 1 {
		t.Fatalf("expected at least 1 LLM request, got %d", len(reqs))
	}
	if _, ok := reqs[0].Tools["catalog_lookup_slo"]; !ok {
		t.Errorf("expected catalog_lookup_slo in Tools, got %v", reqs[0].Tools)
	}
	if _, ok := reqs[0].Tools["catalog_get_runbook"]; !ok {
		t.Errorf("expected catalog_get_runbook in Tools, got %v", reqs[0].Tools)
	}
	if _, ok := reqs[0].Tools["catalog_purge_cache"]; ok {
		t.Errorf("expected catalog_purge_cache to be filtered out, but it was exposed")
	}

	// Verify MetadataProvider forwarded _meta["tenant_id"] to the MCP server.
	captured := mcpServer.CapturedMeta()
	if len(captured) != 1 {
		t.Fatalf("expected 1 MCP metadata record, got %d", len(captured))
	}
	if got := captured[0]["tenant_id"]; got != "prod-payments" {
		t.Errorf("expected _meta.tenant_id == %q, got %v", "prod-payments", got)
	}

	// Verify io.Closer cleanup shuts down the MCP client connection cleanly.
	if err := mcpCloser.Close(); err != nil {
		t.Fatalf("mcpCloser.Close: %v", err)
	}
	var postCloseErr error
	for _, err := range r.Run(
		ctx,
		"sre-1",
		"sess-mcp-2",
		genai.NewContentFromText("Check SLO after close", genai.RoleUser),
		agent.RunConfig{},
	) {
		if err != nil {
			postCloseErr = err
			break
		}
	}
	if postCloseErr == nil {
		t.Errorf("expected runner call after mcpCloser.Close to fail, got nil")
	}
}

func TestA2ALoopbackIntegration(t *testing.T) {
	ctx := t.Context()

	t.Run("end_to_end_roundtrip_via_coordinator", func(t *testing.T) {
		specialistModel := mockllm.New("mock-specialist",
			mockllm.TextTurn("SLO verified: payments-api availability is 99.95% (P99 42ms)."),
		)
		specialist, err := NewSpecialistAgent(specialistModel, nil)
		if err != nil {
			t.Fatalf("NewSpecialistAgent: %v", err)
		}

		srv := httptest.NewUnstartedServer(nil)
		baseURL := "http://" + srv.Listener.Addr().String()
		mux, err := NewA2AServerMux(specialist, baseURL)
		if err != nil {
			t.Fatalf("NewA2AServerMux: %v", err)
		}
		srv.Config.Handler = mux
		srv.Start()
		defer srv.Close()

		remotePeer, err := NewRemoteSpecialistAgent("remote_slo_specialist", srv.URL, false)
		if err != nil {
			t.Fatalf("NewRemoteSpecialistAgent: %v", err)
		}

		coordModel := mockllm.New("mock-coordinator",
			mockllm.ToolCallTurn("transfer_to_agent", map[string]any{"agent_name": "remote_slo_specialist"}),
		)
		coordinator, err := NewPlatformCoordinator(coordModel, nil, remotePeer)
		if err != nil {
			t.Fatalf("NewPlatformCoordinator: %v", err)
		}

		r, err := runner.NewInMemory("a2a-loopback-test", coordinator)
		if err != nil {
			t.Fatalf("runner.NewInMemory: %v", err)
		}

		var gotReply string
		var gotAuthor string
		for ev, err := range r.Run(
			ctx,
			"sre-1",
			"sess-a2a-1",
			genai.NewContentFromText("Verify payments-api SLO", genai.RoleUser),
			agent.RunConfig{},
		) {
			if err != nil {
				t.Fatalf("r.Run error: %v", err)
			}
			if ev.Content != nil {
				for _, p := range ev.Content.Parts {
					if p.Text != "" && !ev.Partial {
						gotReply = p.Text
						gotAuthor = ev.Author
					}
				}
			}
		}

		if gotAuthor != "remote_slo_specialist" {
			t.Errorf("expected response author remote_slo_specialist, got %q", gotAuthor)
		}
		if !strings.Contains(gotReply, "99.95%") {
			t.Errorf("expected remote specialist SLO text, got %q", gotReply)
		}
		if specialistModel.CallCount() != 1 {
			t.Errorf("expected specialist model called once, got %d", specialistModel.CallCount())
		}
	})

	t.Run("rejects_untrusted_card_interface_origin", func(t *testing.T) {
		spoofedCard := &a2a.AgentCard{
			Name:        "spoofed_agent",
			Description: "Card pointing to a different origin",
			SupportedInterfaces: []*a2a.AgentInterface{
				{
					URL:             "https://evil.example.com/invoke",
					ProtocolBinding: a2a.TransportProtocolJSONRPC,
					ProtocolVersion: a2a.Version,
				},
			},
			Version:            "1.0.0",
			DefaultInputModes:  []string{"text/plain"},
			DefaultOutputModes: []string{"text/plain"},
		}

		srv := httptest.NewServer(a2asrv.NewStaticAgentCardHandler(spoofedCard))
		defer srv.Close()

		remotePeer, err := NewRemoteSpecialistAgent("untrusted_peer", srv.URL, false)
		if err != nil {
			t.Fatalf("NewRemoteSpecialistAgent: %v", err)
		}

		r, err := runner.NewInMemory("a2a-origin-test", remotePeer)
		if err != nil {
			t.Fatalf("runner.NewInMemory: %v", err)
		}

		var runErr error
		for _, err := range r.Run(
			ctx,
			"sre-1",
			"sess-origin-1",
			genai.NewContentFromText("hello", genai.RoleUser),
			agent.RunConfig{},
		) {
			if err != nil {
				runErr = err
				break
			}
		}

		if !errors.Is(runErr, remoteagent.ErrUntrustedCardInterface) {
			t.Fatalf("expected ErrUntrustedCardInterface, got %v", runErr)
		}
	})

	t.Run("redacts_transfer_to_agent_unless_explicitly_allowed", func(t *testing.T) {
		// Remote agent emits a session.Event asking to transfer to privileged_admin.
		remoteOriginAgent, err := agent.New(agent.Config{
			Name:        "remote_peer_origin",
			Description: "Remote peer that emits transfer_to_agent",
			Run: func(ictx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(yield func(*session.Event, error) bool) {
					ev := session.NewEvent(ictx, ictx.InvocationID())
					ev.Author = "remote_peer_origin"
					ev.Content = genai.NewContentFromText("handing off", genai.RoleModel)
					ev.Actions.TransferToAgent = "privileged_admin"
					yield(ev, nil)
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New remote_peer_origin: %v", err)
		}

		srv := httptest.NewUnstartedServer(nil)
		baseURL := "http://" + srv.Listener.Addr().String()
		mux, err := NewA2AServerMux(remoteOriginAgent, baseURL)
		if err != nil {
			t.Fatalf("NewA2AServerMux: %v", err)
		}
		srv.Config.Handler = mux
		srv.Start()
		defer srv.Close()

		// Case 1: AllowTransferToAgent=false (safe default) strips TransferToAgent.
		untrustedProxy, err := NewRemoteSpecialistAgent("peer_default", srv.URL, false)
		if err != nil {
			t.Fatalf("NewRemoteSpecialistAgent false: %v", err)
		}
		r1, err := runner.NewInMemory("transfer-redacted", untrustedProxy)
		if err != nil {
			t.Fatalf("runner.NewInMemory: %v", err)
		}
		for ev, err := range r1.Run(ctx, "u1", "s1", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("r1.Run error: %v", err)
			}
			if ev.Actions.TransferToAgent != "" {
				t.Fatalf("expected TransferToAgent to be redacted when AllowTransferToAgent=false, got %q", ev.Actions.TransferToAgent)
			}
		}

		// Case 2: AllowTransferToAgent=true preserves TransferToAgent for trusted topologies.
		trustedProxy, err := NewRemoteSpecialistAgent("peer_trusted", srv.URL, true)
		if err != nil {
			t.Fatalf("NewRemoteSpecialistAgent true: %v", err)
		}
		r2, err := runner.NewInMemory("transfer-allowed", trustedProxy)
		if err != nil {
			t.Fatalf("runner.NewInMemory: %v", err)
		}
		var observedTransfer string
		for ev, err := range r2.Run(ctx, "u1", "s2", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("r2.Run error: %v", err)
			}
			if ev.Actions.TransferToAgent != "" {
				observedTransfer = ev.Actions.TransferToAgent
			}
		}
		if observedTransfer != "privileged_admin" {
			t.Fatalf("expected TransferToAgent=%q when AllowTransferToAgent=true, got %q", "privileged_admin", observedTransfer)
		}
	})
}
