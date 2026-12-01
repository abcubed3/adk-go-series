package main

import (
	"context"
	"fmt"
	"log"

	"google.golang.org/genai"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/session"
)

func main() {
	ctx := context.Background()
	services := NewInMemoryServices()

	// 1. Seed a shared artifact template and demonstrate scoped state + StateDelta.
	if _, err := services.Artifact.Save(ctx, &artifact.SaveRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-1",
		FileName:  "postmortem_template",
		Part:      genai.NewPartFromText("Impact -> Timeline -> Root Cause -> Action Items"),
	}); err != nil {
		log.Fatalf("seed template artifact: %v", err)
	}

	triageLLM := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("record_triage", map[string]any{
			"incident_id":       "INC-4021",
			"severity":          "sev1",
			"preferred_region":  "us-central1",
			"policy_version":    "v2.4",
			"trace_token":       "ephemeral-req-99",
			"summary":           "Cloud SQL primary connection pool saturated at 100/100.",
			"save_user_runbook": true,
		}),
		mockllm.TextTurn("Triage recorded for INC-4021; incident-report.md v1 saved."),
	)
	triageAgent, err := NewTemplatedTriageAgent(triageLLM)
	if err != nil {
		log.Fatalf("NewTemplatedTriageAgent: %v", err)
	}
	triageRunner, err := NewConfiguredRunner(AppName, triageAgent, services, nil)
	if err != nil {
		log.Fatalf("NewConfiguredRunner: %v", err)
	}

	reply, _, err := RunTurn(ctx, triageRunner, "alice", "sess-1", "Triage INC-4021 in us-central1", map[string]any{
		session.KeyPrefixTemp + "trace_token": "ephemeral-req-99",
	})
	if err != nil {
		log.Fatalf("triage turn: %v", err)
	}
	fmt.Println("1) Scoped State & Artifact Save:", reply)

	// 2. Index sess-1 into long-term memory and recall it in sess-2 via preloadmemorytool.
	sessResp, err := services.Session.Get(ctx, &session.GetRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-1",
	})
	if err != nil {
		log.Fatalf("get sess-1: %v", err)
	}
	if err := services.Memory.AddSessionToMemory(ctx, sessResp.Session); err != nil {
		log.Fatalf("AddSessionToMemory: %v", err)
	}

	recallLLM := mockllm.New("mock-gemini",
		mockllm.TextTurn("Based on your prior sess-1 incident, INC-4021 saturated Cloud SQL in us-central1."),
	)
	recallAgent, err := NewMemoryRecallAgent(recallLLM, true)
	if err != nil {
		log.Fatalf("NewMemoryRecallAgent: %v", err)
	}
	recallRunner, err := NewConfiguredRunner(AppName, recallAgent, services, nil)
	if err != nil {
		log.Fatalf("NewConfiguredRunner(recall): %v", err)
	}
	recallReply, _, err := RunTurn(ctx, recallRunner, "alice", "sess-2", "What happened with INC-4021?", nil)
	if err != nil {
		log.Fatalf("recall turn: %v", err)
	}
	fmt.Println("2) Preloaded Memory Recall:", recallReply)

	// 3. Load versioned artifact payload on demand using loadartifactstool.
	artLLM := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("load_artifacts", map[string]any{
			"artifact_names": []string{"incident-report.md"},
		}),
		mockllm.TextTurn("Loaded incident-report.md: sev1 Cloud SQL connection pool saturation."),
	)
	artAgent, err := NewArtifactReaderAgent(artLLM)
	if err != nil {
		log.Fatalf("NewArtifactReaderAgent: %v", err)
	}
	artRunner, err := NewConfiguredRunner(AppName, artAgent, services, nil)
	if err != nil {
		log.Fatalf("NewConfiguredRunner(artifact): %v", err)
	}
	artReply, _, err := RunTurn(ctx, artRunner, "alice", "sess-1", "Summarize incident-report.md", nil)
	if err != nil {
		log.Fatalf("artifact turn: %v", err)
	}
	fmt.Println("3) Versioned Artifact Load:", artReply)
}
