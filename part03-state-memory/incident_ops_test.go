package main

import (
	"context"
	"strings"
	"testing"

	"google.golang.org/genai"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

func systemInstructionText(req *model.LLMRequest) string {
	if req == nil || req.Config == nil || req.Config.SystemInstruction == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range req.Config.SystemInstruction.Parts {
		if p != nil && p.Text != "" {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

func TestScopedStateAndTempEviction(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	services := NewInMemoryServices()

	llm := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("record_triage", map[string]any{
			"incident_id":      "INC-4021",
			"severity":         "sev1",
			"preferred_region": "us-central1",
			"policy_version":   "v2.4",
			"trace_token":      "ephemeral-req-99",
			"summary":          "Connection pool exhaustion",
		}),
		mockllm.TextTurn("Recorded INC-4021."),
		mockllm.TextTurn("Second turn checked."),
	)
	ag, err := NewTemplatedTriageAgent(llm)
	if err != nil {
		t.Fatalf("NewTemplatedTriageAgent: %v", err)
	}
	r, err := NewConfiguredRunner(AppName, ag, services, nil)
	if err != nil {
		t.Fatalf("NewConfiguredRunner: %v", err)
	}

	// Turn 1 sets app:, user:, temp:, and session-local keys via tool + WithStateDelta.
	_, _, err = RunTurn(ctx, r, "alice", "sess-a", "Triage INC-4021", map[string]any{
		session.KeyPrefixTemp + "trace_token": "ephemeral-req-99",
	})
	if err != nil {
		t.Fatalf("RunTurn 1: %v", err)
	}

	// Within Turn 1, after record_triage ran, the second model call should see
	// the populated {temp:trace_token?}, {user:preferred_region?}, {app:policy_version?}.
	reqs := llm.Requests()
	if len(reqs) < 2 {
		t.Fatalf("expected >= 2 LLM requests in turn 1, got %d", len(reqs))
	}
	secondSys := systemInstructionText(reqs[1])
	for _, want := range []string{"policy v2.4", "region: us-central1", "Active incident: INC-4021 (trace=ephemeral-req-99)"} {
		if !strings.Contains(secondSys, want) {
			t.Errorf("second LLM request system instruction missing %q:\n%s", want, secondSys)
		}
	}

	// Verify persisted session events do NOT retain temp: keys in EventActions.StateDelta,
	// and stored session state does not contain temp:trace_token.
	sessAResp, err := services.Session.Get(ctx, &session.GetRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-a",
	})
	if err != nil {
		t.Fatalf("Get sess-a: %v", err)
	}
	for ev := range sessAResp.Session.Events().All() {
		for k := range ev.Actions.StateDelta {
			if strings.HasPrefix(k, session.KeyPrefixTemp) {
				t.Errorf("persisted event %s leaked temp key %q in StateDelta", ev.ID, k)
			}
		}
	}
	if v, err := sessAResp.Session.State().Get(session.KeyPrefixTemp + "trace_token"); err == nil {
		t.Errorf("persisted sess-a state unexpectedly retained temp:trace_token = %v", v)
	}

	// Turn 2 in same session: temp:trace_token must be gone; persistent keys remain.
	if _, _, err := RunTurn(ctx, r, "alice", "sess-a", "Status check", nil); err != nil {
		t.Fatalf("RunTurn 2: %v", err)
	}
	thirdSys := systemInstructionText(llm.LastRequest())
	if strings.Contains(thirdSys, "ephemeral-req-99") {
		t.Errorf("temp:trace_token leaked into Turn 2 system instruction:\n%s", thirdSys)
	}
	if !strings.Contains(thirdSys, "Active incident: INC-4021 (trace=)") {
		t.Errorf("expected empty trace= on Turn 2, got:\n%s", thirdSys)
	}

	// Cross-session isolation for alice (sess-b): sees app: + user:, NOT session-local incident_id.
	sessBResp, err := services.Session.Create(ctx, &session.CreateRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-b",
	})
	if err != nil {
		t.Fatalf("Create sess-b: %v", err)
	}
	if got, err := sessBResp.Session.State().Get(session.KeyPrefixApp + "policy_version"); err != nil || got != "v2.4" {
		t.Errorf("sess-b app:policy_version = (%v, %v), want v2.4", got, err)
	}
	if got, err := sessBResp.Session.State().Get(session.KeyPrefixUser + "preferred_region"); err != nil || got != "us-central1" {
		t.Errorf("sess-b user:preferred_region = (%v, %v), want us-central1", got, err)
	}
	if _, err := sessBResp.Session.State().Get("incident_id"); err == nil {
		t.Errorf("sess-b unexpectedly inherited session-local incident_id from sess-a")
	}

	// Cross-user isolation for bob (sess-c): sees app:, NOT alice's user:preferred_region.
	sessCResp, err := services.Session.Create(ctx, &session.CreateRequest{
		AppName:   AppName,
		UserID:    "bob",
		SessionID: "sess-c",
	})
	if err != nil {
		t.Fatalf("Create sess-c: %v", err)
	}
	if got, err := sessCResp.Session.State().Get(session.KeyPrefixApp + "policy_version"); err != nil || got != "v2.4" {
		t.Errorf("sess-c app:policy_version = (%v, %v), want v2.4", got, err)
	}
	if _, err := sessCResp.Session.State().Get(session.KeyPrefixUser + "preferred_region"); err == nil {
		t.Errorf("sess-c unexpectedly saw alice's user:preferred_region")
	}
}

func TestInstructionTemplatingAndProvider(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	services := NewInMemoryServices()

	if _, err := services.Artifact.Save(ctx, &artifact.SaveRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-tmpl",
		FileName:  "postmortem_template",
		Part:      genai.NewPartFromText("Timeline->RootCause->Mitigation"),
	}); err != nil {
		t.Fatalf("Save artifact: %v", err)
	}

	triageLLM := mockllm.New("mock-gemini", mockllm.TextTurn("templated ok"))
	triageAg, err := NewTemplatedTriageAgent(triageLLM)
	if err != nil {
		t.Fatalf("NewTemplatedTriageAgent: %v", err)
	}
	r1, err := NewConfiguredRunner(AppName, triageAg, services, nil)
	if err != nil {
		t.Fatalf("NewConfiguredRunner: %v", err)
	}
	_, _, err = RunTurn(ctx, r1, "alice", "sess-tmpl", "hi", map[string]any{
		session.KeyPrefixApp + "policy_version":    "v3.0",
		session.KeyPrefixUser + "preferred_region": "europe-west4",
		"incident_id":                              "INC-88",
	})
	if err != nil {
		t.Fatalf("RunTurn templated: %v", err)
	}
	sys1 := systemInstructionText(triageLLM.LastRequest())
	for _, want := range []string{"policy v3.0", "europe-west4", "INC-88", "Timeline->RootCause->Mitigation"} {
		if !strings.Contains(sys1, want) {
			t.Errorf("templated system instruction missing %q:\n%s", want, sys1)
		}
	}

	// InstructionProvider + instructionutil.InjectSessionState preserves ${DO_NOT_EXPAND}
	// while expanding {user:preferred_region?}, {incident_id?}, and {app:policy_version?}.
	provLLM := mockllm.New("mock-gemini", mockllm.TextTurn("provider ok"))
	provAg, err := NewInstructionProviderAgent(provLLM)
	if err != nil {
		t.Fatalf("NewInstructionProviderAgent: %v", err)
	}
	r2, err := NewConfiguredRunner(AppName, provAg, services, nil)
	if err != nil {
		t.Fatalf("NewConfiguredRunner(provider): %v", err)
	}
	if _, _, err := RunTurn(ctx, r2, "alice", "sess-tmpl", "check", nil); err != nil {
		t.Fatalf("RunTurn provider: %v", err)
	}
	sys2 := systemInstructionText(provLLM.LastRequest())
	wantSubstr := "Operator europe-west4 handling INC-88 under v3.0 (literal=${DO_NOT_EXPAND})."
	if !strings.Contains(sys2, wantSubstr) {
		t.Errorf("InstructionProvider system instruction = %q, want substring %q", sys2, wantSubstr)
	}
}

func TestCrossSessionMemoryRecall(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	services := NewInMemoryServices()

	// Seed session-1 with an explicit event mentioning Cloud Spanner hotspotting.
	sessResp, err := services.Session.Create(ctx, &session.CreateRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "past-sess",
	})
	if err != nil {
		t.Fatalf("Create past-sess: %v", err)
	}
	ev := session.NewEvent(ctx, "inv-past")
	ev.Author = "user"
	ev.LLMResponse = model.LLMResponse{
		Content: genai.NewContentFromText("Remember: Spanner hotspotting happened on monotonic UUIDv1 keys.", genai.RoleUser),
	}
	if err := services.Session.AppendEvent(ctx, sessResp.Session, ev); err != nil {
		t.Fatalf("AppendEvent: %v", err)
	}
	updated, err := services.Session.Get(ctx, &session.GetRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "past-sess",
	})
	if err != nil {
		t.Fatalf("Get past-sess: %v", err)
	}
	if err := services.Memory.AddSessionToMemory(ctx, updated.Session); err != nil {
		t.Fatalf("AddSessionToMemory: %v", err)
	}

	// Incremental EventAdder check: append an extra event directly.
	deltaEv := session.NewEvent(ctx, "inv-delta")
	deltaEv.Author = "agent"
	deltaEv.LLMResponse = model.LLMResponse{
		Content: genai.NewContentFromText("Mitigation: bit-reverse keys or use UUIDv4.", genai.RoleModel),
	}
	if err := memory.AddEventsToMemory(ctx, services.Memory, &memory.AddEventsRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "past-sess",
		Events:    []*session.Event{deltaEv},
	}); err != nil {
		t.Fatalf("AddEventsToMemory: %v", err)
	}

	// A. preloadmemorytool automatically injects <PAST_CONVERSATIONS> into SystemInstruction.
	preloadLLM := mockllm.New("mock-gemini", mockllm.TextTurn("Use UUIDv4 or bit-reversed keys to avoid Spanner hotspotting."))
	preloadAg, err := NewMemoryRecallAgent(preloadLLM, true)
	if err != nil {
		t.Fatalf("NewMemoryRecallAgent(preload): %v", err)
	}
	rPreload, err := NewConfiguredRunner(AppName, preloadAg, services, nil)
	if err != nil {
		t.Fatalf("NewConfiguredRunner: %v", err)
	}
	if _, _, err := RunTurn(ctx, rPreload, "alice", "new-sess-1", "How did we fix Spanner hotspotting?", nil); err != nil {
		t.Fatalf("RunTurn preload: %v", err)
	}
	sysPreload := systemInstructionText(preloadLLM.LastRequest())
	if !strings.Contains(sysPreload, "<PAST_CONVERSATIONS>") || !strings.Contains(sysPreload, "Spanner hotspotting") {
		t.Errorf("preloadmemorytool did not inject past conversations:\n%s", sysPreload)
	}

	// B. loadmemorytool lets the model call load_memory explicitly on demand.
	loadLLM := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("load_memory", map[string]any{"query": "Spanner hotspotting"}),
		mockllm.TextTurn("Found memory: bit-reverse keys or UUIDv4."),
	)
	loadAg, err := NewMemoryRecallAgent(loadLLM, false)
	if err != nil {
		t.Fatalf("NewMemoryRecallAgent(load): %v", err)
	}
	rLoad, err := NewConfiguredRunner(AppName, loadAg, services, nil)
	if err != nil {
		t.Fatalf("NewConfiguredRunner(load): %v", err)
	}
	reply, _, err := RunTurn(ctx, rLoad, "alice", "new-sess-2", "Search memory for Spanner hotspotting.", nil)
	if err != nil {
		t.Fatalf("RunTurn load_memory: %v", err)
	}
	if !strings.Contains(reply, "UUIDv4") {
		t.Errorf("unexpected load_memory reply: %q", reply)
	}
	if loadLLM.CallCount() != 2 {
		t.Errorf("expected 2 LLM calls for load_memory round-trip, got %d", loadLLM.CallCount())
	}
}

func TestVersionedArtifactsAndLoadArtifactsTool(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	services := NewInMemoryServices()

	// Save v1 then v2 of incident-report.md, plus user:runbook.txt.
	llm := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("record_triage", map[string]any{
			"incident_id":       "INC-500",
			"severity":          "sev2",
			"summary":           "Initial draft v1",
			"save_user_runbook": true,
		}),
		mockllm.TextTurn("v1 saved"),
		mockllm.ToolCallTurn("record_triage", map[string]any{
			"incident_id": "INC-500",
			"severity":    "sev1",
			"summary":     "Escalated draft v2",
		}),
		mockllm.TextTurn("v2 saved"),
	)
	triageAg, err := NewTemplatedTriageAgent(llm)
	if err != nil {
		t.Fatalf("NewTemplatedTriageAgent: %v", err)
	}
	rTriage, err := NewConfiguredRunner(AppName, triageAg, services, nil)
	if err != nil {
		t.Fatalf("NewConfiguredRunner: %v", err)
	}
	if _, _, err := RunTurn(ctx, rTriage, "alice", "sess-art-1", "save v1", nil); err != nil {
		t.Fatalf("RunTurn v1: %v", err)
	}
	if _, _, err := RunTurn(ctx, rTriage, "alice", "sess-art-1", "save v2", nil); err != nil {
		t.Fatalf("RunTurn v2: %v", err)
	}

	versionsResp, err := services.Artifact.Versions(ctx, &artifact.VersionsRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-art-1",
		FileName:  "incident-report.md",
	})
	if err != nil {
		t.Fatalf("Versions: %v", err)
	}
	if len(versionsResp.Versions) != 2 {
		t.Fatalf("expected 2 versions, got %v", versionsResp.Versions)
	}

	v1, err := services.Artifact.Load(ctx, &artifact.LoadRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-art-1",
		FileName:  "incident-report.md",
		Version:   1,
	})
	if err != nil {
		t.Fatalf("Load v1: %v", err)
	}
	if !strings.Contains(string(v1.Part.InlineData.Data), "Initial draft v1") {
		t.Errorf("unexpected v1 payload: %s", string(v1.Part.InlineData.Data))
	}

	// Verify user:runbook.txt is readable from a completely different session ID for alice.
	userRunbook, err := services.Artifact.Load(ctx, &artifact.LoadRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "other-session-999",
		FileName:  "user:runbook.txt",
	})
	if err != nil {
		t.Fatalf("Load user:runbook.txt cross-session: %v", err)
	}
	if !strings.Contains(userRunbook.Part.Text, "INC-500") {
		t.Errorf("unexpected user:runbook.txt text: %q", userRunbook.Part.Text)
	}

	// Verify loadartifactstool injects artifact list into instructions and loads v2 content on call.
	// Seed a clean session for readerAg with v1 and v2 of incident-report.md.
	for _, body := range []string{"Initial draft v1", "Escalated draft v2"} {
		if _, err := services.Artifact.Save(ctx, &artifact.SaveRequest{
			AppName:   AppName,
			UserID:    "alice",
			SessionID: "sess-art-read",
			FileName:  "incident-report.md",
			Part:      &genai.Part{InlineData: &genai.Blob{MIMEType: "text/markdown", Data: []byte(body)}},
		}); err != nil {
			t.Fatalf("Save artifact for reader: %v", err)
		}
	}

	readerLLM := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("load_artifacts", map[string]any{
			"artifact_names": []string{"incident-report.md"},
		}),
		mockllm.TextTurn("Latest report shows sev1 Escalated draft v2."),
	)
	readerAg, err := NewArtifactReaderAgent(readerLLM)
	if err != nil {
		t.Fatalf("NewArtifactReaderAgent: %v", err)
	}
	rReader, err := NewConfiguredRunner(AppName, readerAg, services, nil)
	if err != nil {
		t.Fatalf("NewConfiguredRunner(reader): %v", err)
	}
	reply, _, err := RunTurn(ctx, rReader, "alice", "sess-art-read", "Read incident-report.md", nil)
	if err != nil {
		t.Fatalf("RunTurn reader: %v", err)
	}
	if !strings.Contains(reply, "Escalated draft v2") {
		t.Errorf("unexpected reader reply: %q", reply)
	}

	// Check that the second model request received the injected artifact bytes from loadartifactstool.
	reqs := readerLLM.Requests()
	if len(reqs) != 2 {
		t.Fatalf("expected 2 requests to readerLLM, got %d", len(reqs))
	}
	if !strings.Contains(systemInstructionText(reqs[0]), "incident-report.md") {
		t.Errorf("expected loadartifactstool to list incident-report.md in system instruction")
	}
	var sawLoadedBytes bool
	for _, c := range reqs[1].Contents {
		for _, p := range c.Parts {
			if p != nil && p.InlineData != nil && strings.Contains(string(p.InlineData.Data), "Escalated draft v2") {
				sawLoadedBytes = true
			}
		}
	}
	if !sawLoadedBytes {
		t.Errorf("expected second LLMRequest.Contents to contain loaded v2 artifact bytes")
	}
}

func TestCompactionPreservesStateTemplating(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	services := NewInMemoryServices()

	summarizerLLM := mockllm.NewDynamic("summarizer", func(_ context.Context, _ *model.LLMRequest, _ bool) (*mockllm.Turn, error) {
		t := mockllm.TextTurn("Conversation Language: English\nDurable facts: region=us-east1")
		return &t, nil
	})
	summarizer, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{
		Model: summarizerLLM,
	})
	if err != nil {
		t.Fatalf("NewLLMSummarizer: %v", err)
	}

	agentLLM := mockllm.NewDynamic("agent", func(_ context.Context, _ *model.LLMRequest, _ bool) (*mockllm.Turn, error) {
		t := mockllm.TextTurn("ack")
		return &t, nil
	})
	ag, err := NewTemplatedTriageAgent(agentLLM)
	if err != nil {
		t.Fatalf("NewTemplatedTriageAgent: %v", err)
	}

	r, err := NewConfiguredRunner(AppName, ag, services, &compaction.Config{
		CompactionInterval: 2,
		OverlapSize:        0,
		Summarizer:         summarizer,
	})
	if err != nil {
		t.Fatalf("NewConfiguredRunner: %v", err)
	}

	if _, _, err := RunTurn(ctx, r, "alice", "sess-comp", "Turn 1", map[string]any{
		session.KeyPrefixUser + "preferred_region": "us-east1",
	}); err != nil {
		t.Fatalf("Turn 1: %v", err)
	}
	if _, _, err := RunTurn(ctx, r, "alice", "sess-comp", "Turn 2", nil); err != nil {
		t.Fatalf("Turn 2: %v", err)
	}

	sessResp, err := services.Session.Get(ctx, &session.GetRequest{
		AppName:   AppName,
		UserID:    "alice",
		SessionID: "sess-comp",
	})
	if err != nil {
		t.Fatalf("Get sess-comp: %v", err)
	}
	var sawCompaction bool
	for ev := range sessResp.Session.Events().All() {
		if ev.Actions.Compaction != nil {
			sawCompaction = true
			break
		}
	}
	if !sawCompaction {
		t.Errorf("expected sliding-window compaction event after 2 invocations")
	}

	// Turn 3 still receives {user:preferred_region?} from session state verbatim.
	if _, _, err := RunTurn(ctx, r, "alice", "sess-comp", "Turn 3", nil); err != nil {
		t.Fatalf("Turn 3: %v", err)
	}
	if sys := systemInstructionText(agentLLM.LastRequest()); !strings.Contains(sys, "region: us-east1") {
		t.Errorf("expected {user:preferred_region?} to survive compaction, got:\n%s", sys)
	}
}
