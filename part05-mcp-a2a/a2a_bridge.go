package main

import (
	"fmt"
	"net/http"
	"net/url"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

const a2aInvokePath = "/invoke"

// NewSpecialistAgent builds the domain specialist agent backed by MCP catalog
// tools. In production, this runs in its own microservice and is exposed via A2A.
func NewSpecialistAgent(m model.LLM, catalogToolset tool.Toolset) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new specialist agent: model must not be nil")
	}

	var toolsets []tool.Toolset
	if catalogToolset != nil {
		toolsets = []tool.Toolset{catalogToolset}
	}

	return llmagent.New(llmagent.Config{
		Name:        "slo_specialist",
		Description: "Looks up service SLO targets and incident runbooks from the enterprise catalog.",
		Model:       m,
		Instruction: "You are an SRE catalog specialist. Use catalog tools to retrieve SLO targets " +
			"and mitigation runbooks, and reply concisely with verified metrics.",
		Toolsets: toolsets,
	})
}

// BuildSpecialistAgentCard constructs an A2A v2 AgentCard describing ag and its
// JSON-RPC invocation interface.
func BuildSpecialistAgentCard(ag agent.Agent, baseURL string) (*a2a.AgentCard, error) {
	u, err := url.Parse(baseURL)
	if err != nil {
		return nil, fmt.Errorf("parse base URL %q: %w", baseURL, err)
	}

	return &a2a.AgentCard{
		Name:        ag.Name(),
		Description: ag.Description(),
		SupportedInterfaces: []*a2a.AgentInterface{
			{
				URL:             u.JoinPath(a2aInvokePath).String(),
				ProtocolBinding: a2a.TransportProtocolJSONRPC,
				ProtocolVersion: a2a.Version,
			},
		},
		Version:            "1.0.0",
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
		Skills:             adka2a.BuildAgentSkills(ag),
		Capabilities:       a2a.AgentCapabilities{Streaming: true},
	}, nil
}

// NewA2AServerMux mounts the A2A discovery endpoint (/.well-known/agent-card.json)
// and JSON-RPC execution endpoint (/invoke) backed by adka2a.NewExecutor.
func NewA2AServerMux(ag agent.Agent, baseURL string, extraOpts ...adka2a.ExecutorConfig) (http.Handler, error) {
	if ag == nil {
		return nil, fmt.Errorf("new a2a server mux: agent must not be nil")
	}

	card, err := BuildSpecialistAgentCard(ag, baseURL)
	if err != nil {
		return nil, err
	}

	execCfg := adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        ag.Name(),
			Agent:          ag,
			SessionService: session.InMemoryService(),
		},
	}
	if len(extraOpts) > 0 && extraOpts[0].RunnerConfig.Agent != nil {
		execCfg = extraOpts[0]
	}

	mux := http.NewServeMux()
	mux.Handle(a2asrv.WellKnownAgentCardPath, a2asrv.NewStaticAgentCardHandler(card))

	executor := adka2a.NewExecutor(execCfg)
	requestHandler := a2asrv.NewHandler(executor)
	mux.Handle(a2aInvokePath, a2asrv.NewJSONRPCHandler(requestHandler))

	return mux, nil
}

// NewRemoteSpecialistAgent builds a local ADK proxy for a remote A2A peer.
// allowTransfer controls whether the remote peer's transfer_to_agent metadata
// is honored by the local orchestrator (defaults to false for untrusted peers).
func NewRemoteSpecialistAgent(name, cardSource string, allowTransfer bool) (agent.Agent, error) {
	if name == "" {
		return nil, fmt.Errorf("new remote specialist agent: name must not be empty")
	}
	if cardSource == "" {
		return nil, fmt.Errorf("new remote specialist agent: cardSource must not be empty")
	}

	return remoteagent.NewA2A(remoteagent.A2AConfig{
		Name:                 name,
		Description:          "Remote A2A specialist providing verified service SLOs and runbooks.",
		AgentCardProvider:    remoteagent.NewAgentCardProvider(cardSource),
		AllowTransferToAgent: allowTransfer,
	})
}

// NewPlatformCoordinator creates a root orchestrator agent that pairs local
// MCP tools with a remote A2A specialist sub-agent.
func NewPlatformCoordinator(m model.LLM, localMCP tool.Toolset, remotePeer agent.Agent) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new platform coordinator: model must not be nil")
	}

	var toolsets []tool.Toolset
	if localMCP != nil {
		toolsets = []tool.Toolset{localMCP}
	}

	var subAgents []agent.Agent
	if remotePeer != nil {
		subAgents = []agent.Agent{remotePeer}
	}

	return llmagent.New(llmagent.Config{
		Name:        "platform_coordinator",
		Description: "Coordinates incident triage across local MCP tools and remote A2A specialists.",
		Model:       m,
		Instruction: "Route SLO and runbook verification requests to the remote specialist when needed, " +
			"or call local catalog tools directly.",
		Toolsets:  toolsets,
		SubAgents: subAgents,
	})
}
