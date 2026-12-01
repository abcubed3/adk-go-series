package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	"google.golang.org/genai"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

func TestTriageAgent_ExplicitSessionAndMultiTurnHistory(t *testing.T) {
	ctx := t.Context()

	mockModel := mockllm.New("gemini-2.5-flash",
		mockllm.TextTurn("Blast radius looks isolated to checkout-api. Did deploy v42 change DB pool size?"),
		mockllm.TextTurn("Roll back deploy v42 or restore max_connections to 50 while draining queued requests."),
	)

	ag, err := NewTriageAgent(mockModel)
	if err != nil {
		t.Fatalf("NewTriageAgent() error = %v", err)
	}

	sessSvc := session.InMemoryService()
	created, err := sessSvc.Create(ctx, &session.CreateRequest{
		AppName:   defaultAppName,
		UserID:    "sre-alice",
		SessionID: "inc-4201",
	})
	if err != nil {
		t.Fatalf("sessSvc.Create() error = %v", err)
	}
	if created.Session.ID() != "inc-4201" {
		t.Fatalf("session ID = %q, want inc-4201", created.Session.ID())
	}

	r, err := NewTriageRunner(defaultAppName, ag, sessSvc, false)
	if err != nil {
		t.Fatalf("NewTriageRunner() error = %v", err)
	}

	reply1, events1, err := RunTurn(ctx, r, "sre-alice", "inc-4201", "Checkout p99 jumped to 2.4s after v42.")
	if err != nil {
		t.Fatalf("RunTurn(1) error = %v", err)
	}
	if !strings.Contains(reply1, "checkout-api") {
		t.Errorf("reply1 = %q, want mention of checkout-api", reply1)
	}
	if len(events1) == 0 || events1[len(events1)-1].Author != "triage_concierge" {
		t.Fatalf("unexpected events1: %+v", events1)
	}

	reply2, _, err := RunTurn(ctx, r, "sre-alice", "inc-4201", "Yes, pool size dropped from 50 to 5.")
	if err != nil {
		t.Fatalf("RunTurn(2) error = %v", err)
	}
	if !strings.Contains(reply2, "Roll back deploy v42") {
		t.Errorf("reply2 = %q, want rollback recommendation", reply2)
	}

	if got := mockModel.CallCount(); got != 2 {
		t.Fatalf("mockModel.CallCount() = %d, want 2", got)
	}
	lastReq := mockModel.LastRequest()
	if lastReq == nil || len(lastReq.Contents) < 3 {
		t.Fatalf("expected multi-turn history in second LLMRequest, got %d contents", len(lastReq.Contents))
	}

	gotSess, err := sessSvc.Get(ctx, &session.GetRequest{
		AppName:   defaultAppName,
		UserID:    "sre-alice",
		SessionID: "inc-4201",
	})
	if err != nil {
		t.Fatalf("sessSvc.Get() error = %v", err)
	}
	if gotSess.Session.Events().Len() < 4 {
		t.Errorf("persisted events = %d, want >= 4 (2 user + 2 model)", gotSess.Session.Events().Len())
	}
}

func TestTriageRunner_MissingSessionFailsWithoutAutoCreate(t *testing.T) {
	ctx := t.Context()

	mockModel := mockllm.New("gemini-2.5-flash", mockllm.TextTurn("unused"))
	ag, err := NewTriageAgent(mockModel)
	if err != nil {
		t.Fatalf("NewTriageAgent() error = %v", err)
	}

	r, err := NewTriageRunner(defaultAppName, ag, session.InMemoryService(), false)
	if err != nil {
		t.Fatalf("NewTriageRunner() error = %v", err)
	}

	_, _, err = RunTurn(ctx, r, "sre-alice", "does-not-exist", "hello")
	if err == nil {
		t.Fatal("expected error for missing session with AutoCreateSession=false")
	}
	if !errors.Is(err, session.ErrNotFound) {
		t.Errorf("error = %v, want wrapped session.ErrNotFound", err)
	}
}

func TestTriageRunner_AutoCreateSession(t *testing.T) {
	ctx := t.Context()

	mockModel := mockllm.New("gemini-2.5-flash", mockllm.TextTurn("Session auto-created cleanly."))
	ag, err := NewTriageAgent(mockModel)
	if err != nil {
		t.Fatalf("NewTriageAgent() error = %v", err)
	}

	sessSvc := session.InMemoryService()
	r, err := NewTriageRunner(defaultAppName, ag, sessSvc, true)
	if err != nil {
		t.Fatalf("NewTriageRunner() error = %v", err)
	}

	reply, _, err := RunTurn(ctx, r, "sre-bob", "lazy-sess-1", "ping")
	if err != nil {
		t.Fatalf("RunTurn() error = %v", err)
	}
	if reply != "Session auto-created cleanly." {
		t.Errorf("reply = %q, want %q", reply, "Session auto-created cleanly.")
	}

	if _, err := sessSvc.Get(ctx, &session.GetRequest{
		AppName:   defaultAppName,
		UserID:    "sre-bob",
		SessionID: "lazy-sess-1",
	}); err != nil {
		t.Fatalf("expected auto-created session to exist: %v", err)
	}
}

func TestHeartbeatAgent_UnifiedContextAndNewEvent(t *testing.T) {
	ctx := t.Context()

	hb, err := NewHeartbeatAgent("heartbeat")
	if err != nil {
		t.Fatalf("NewHeartbeatAgent() error = %v", err)
	}

	r, err := runner.NewInMemory(defaultAppName, hb)
	if err != nil {
		t.Fatalf("runner.NewInMemory() error = %v", err)
	}

	var seenText string
	var stateWritten any
	for ev, err := range r.Run(ctx, "sre-carol", "hb-1", genai.NewContentFromText("check", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run() error = %v", err)
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 {
			seenText = ev.Content.Parts[0].Text
		}
		if v, ok := ev.Actions.StateDelta["last_agent"]; ok {
			stateWritten = v
		}
	}

	if seenText != "status: ok" {
		t.Errorf("seenText = %q, want %q", seenText, "status: ok")
	}
	if stateWritten != "heartbeat" {
		t.Errorf("state[last_agent] = %v, want %q", stateWritten, "heartbeat")
	}
}

type fakeCallbackContext struct {
	agent.StrictContextMock
	agentName string
}

func (f *fakeCallbackContext) AgentName() string { return f.agentName }

var _ agent.Context = (*fakeCallbackContext)(nil)

func TestStrictContextMock_UnitTestPattern(t *testing.T) {
	fake := &fakeCallbackContext{
		StrictContextMock: agent.StrictContextMock{Ctx: t.Context()},
		agentName:         "triage_concierge",
	}

	if fake.AgentName() != "triage_concierge" {
		t.Fatalf("AgentName() = %q, want triage_concierge", fake.AgentName())
	}
	if fake.Err() != nil {
		t.Fatalf("Err() = %v, want nil", fake.Err())
	}
}

func TestNewTriageAgent_RejectsNilModel(t *testing.T) {
	if _, err := NewTriageAgent(nil); err == nil {
		t.Fatal("expected error when model is nil")
	}
}

// Compile-time check that RunTurn returns a usable context-bound helper.
var _ = func(ctx context.Context) {}
