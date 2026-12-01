// Package main implements Part 1 of the "Google ADK in Go (v2.8.0)" series:
// a production-structured Incident Triage Concierge demonstrating model.LLM,
// llmagent.New, runner.Runner, session.InMemoryService, and launcher/full.
package main

import (
	"context"
	"fmt"
	"iter"
	"log"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

const (
	defaultAppName   = "incident-triage-concierge"
	defaultModelName = "gemini-2.5-flash"
)

// NewTriageAgent builds the root LlmAgent for Part 1. Accepting model.LLM
// directly keeps agent construction decoupled from network credentials so
// tests can inject internal/mockllm without touching production code.
func NewTriageAgent(m model.LLM) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new triage agent: model must not be nil")
	}

	temp := float32(0.2)
	return llmagent.New(llmagent.Config{
		Name:        "triage_concierge",
		Description: "Triages production service incidents, clarifies blast radius, and proposes safe first-response actions.",
		Model:       m,
		Instruction: "You are a concise, systems-minded Google Cloud reliability engineer. " +
			"For every incident report: (1) identify likely blast radius, (2) ask at most two clarifying questions " +
			"if telemetry is missing, and (3) propose safe, reversible mitigation steps first.",
		GenerateContentConfig: &genai.GenerateContentConfig{
			Temperature: &temp,
		},
	})
}

// NewTriageRunner wires an agent and session.Service into an ADK Runner.
// Passing AutoCreateSession: false requires explicit session lifecycle control;
// pass true when callers rely on the runner to lazily provision sessions.
func NewTriageRunner(appName string, rootAgent agent.Agent, sessSvc session.Service, autoCreate bool) (*runner.Runner, error) {
	if appName == "" {
		appName = defaultAppName
	}
	if sessSvc == nil {
		sessSvc = session.InMemoryService()
	}
	return runner.New(runner.Config{
		AppName:           appName,
		Agent:             rootAgent,
		SessionService:    sessSvc,
		AutoCreateSession: autoCreate,
	})
}

// RunTurn sends a single user message through the Runner and returns the
// concatenated text from the final response event alongside all yielded events.
func RunTurn(ctx context.Context, r *runner.Runner, userID, sessionID, prompt string) (string, []*session.Event, error) {
	if r == nil {
		return "", nil, fmt.Errorf("run turn: runner must not be nil")
	}
	userMsg := genai.NewContentFromText(prompt, genai.RoleUser)
	runCfg := agent.RunConfig{
		StreamingMode: agent.StreamingModeNone,
	}

	var events []*session.Event
	var finalText strings.Builder

	for ev, err := range r.Run(ctx, userID, sessionID, userMsg, runCfg) {
		if err != nil {
			return "", events, fmt.Errorf("runner turn failed: %w", err)
		}
		if ev == nil {
			continue
		}
		events = append(events, ev)
		if ev.IsFinalResponse() && ev.Content != nil {
			for _, part := range ev.Content.Parts {
				if part != nil && part.Text != "" && !part.Thought {
					finalText.WriteString(part.Text)
				}
			}
		}
	}

	return finalText.String(), events, nil
}

// NewHeartbeatAgent demonstrates building a deterministic custom agent with
// agent.New, unified agent.Context in BeforeAgentCallbacks, and v2's
// context-aware session.NewEvent(ctx, invocationID).
func NewHeartbeatAgent(name string) (agent.Agent, error) {
	return agent.New(agent.Config{
		Name:        name,
		Description: "Emits a deterministic readiness event using ADK v2 unified agent.Context.",
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(ctx agent.Context) (*genai.Content, error) {
				if err := ctx.State().Set("last_agent", ctx.AgentName()); err != nil {
					return nil, err
				}
				return nil, nil
			},
		},
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = ctx.Agent().Name()
				ev.Branch = ctx.Branch()
				ev.LLMResponse = model.LLMResponse{
					Content:      genai.NewContentFromText("status: ok", genai.RoleModel),
					TurnComplete: true,
				}
				yield(ev, nil)
			}
		},
	})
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

	rootAgent, err := NewTriageAgent(llm)
	if err != nil {
		log.Fatalf("create triage agent: %v", err)
	}

	// If no launcher subcommand (e.g. "console" or "web") is supplied,
	// run a single direct Runner turn to demonstrate the programmatic API.
	if len(os.Args) == 1 {
		sessSvc := session.InMemoryService()
		r, err := NewTriageRunner(defaultAppName, rootAgent, sessSvc, true)
		if err != nil {
			log.Fatalf("create runner: %v", err)
		}
		reply, _, err := RunTurn(ctx, r, "oncall-user", "session-001", "Checkout p99 latency spiked from 120ms to 2.4s after deploy v42.")
		if err != nil {
			log.Fatalf("run turn: %v", err)
		}
		fmt.Println(reply)
		return
	}

	l := full.NewLauncher()
	if err := l.Execute(ctx, &launcher.Config{
		AgentLoader: agent.NewSingleLoader(rootAgent),
	}, os.Args[1:]); err != nil {
		log.Fatalf("launcher failed: %v", err)
	}
}
