// Package main implements Part 5 of the "Google ADK in Go (v2.8.0)" series:
// an Incident Platform Coordinator combining filtered MCP toolsets (mcptoolset)
// with cross-process A2A v2 interoperability (server/adka2a/v2 & agent/remoteagent/v2).
package main

import (
	"context"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"syscall"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/model/gemini"
)

func startLocalSpecialistA2AServer(ctx context.Context, specialist agent.Agent) (string, func() error, error) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", nil, fmt.Errorf("listen loopback: %w", err)
	}

	baseURL := (&url.URL{Scheme: "http", Host: listener.Addr().String()}).String()
	mux, err := NewA2AServerMux(specialist, baseURL)
	if err != nil {
		_ = listener.Close()
		return "", nil, err
	}

	srv := &http.Server{Handler: mux}
	go func() {
		<-ctx.Done()
		_ = srv.Close()
	}()
	go func() {
		if err := srv.Serve(listener); err != nil && err != http.ErrServerClosed {
			log.Printf("a2a server error: %v", err)
		}
	}()

	return baseURL, srv.Close, nil
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	m, err := gemini.NewModel(ctx, "gemini-2.5-flash", &genai.ClientConfig{
		APIKey: os.Getenv("GOOGLE_API_KEY"),
	})
	if err != nil {
		log.Fatalf("create gemini model: %v", err)
	}

	mcpServer := NewCatalogMCPServer()
	clientTransport, serverSess, err := mcpServer.ConnectInMemory(ctx)
	if err != nil {
		log.Fatalf("connect in-memory mcp server: %v", err)
	}
	defer func() { _ = serverSess.Close() }()

	// Filter out destructive purge_cache so the specialist only sees read-only tools.
	filteredCatalog, mcpCloser, err := NewFilteredCatalogToolset(
		clientTransport,
		[]string{"catalog_lookup_slo", "catalog_get_runbook"},
	)
	if err != nil {
		log.Fatalf("create filtered mcp toolset: %v", err)
	}
	defer func() { _ = mcpCloser.Close() }()

	specialist, err := NewSpecialistAgent(m, filteredCatalog)
	if err != nil {
		log.Fatalf("create specialist agent: %v", err)
	}

	a2aURL, stopServer, err := startLocalSpecialistA2AServer(ctx, specialist)
	if err != nil {
		log.Fatalf("start a2a server: %v", err)
	}
	defer func() { _ = stopServer() }()

	remotePeer, err := NewRemoteSpecialistAgent("remote_slo_specialist", a2aURL, false)
	if err != nil {
		log.Fatalf("create remote specialist proxy: %v", err)
	}

	coordinator, err := NewPlatformCoordinator(m, nil, remotePeer)
	if err != nil {
		log.Fatalf("create platform coordinator: %v", err)
	}

	l := full.NewLauncher()
	if err := l.Execute(ctx, &launcher.Config{
		AgentLoader: agent.NewSingleLoader(coordinator),
	}, os.Args[1:]); err != nil {
		log.Fatalf("run launcher: %v\n\n%s", err, l.CommandLineSyntax())
	}
}
