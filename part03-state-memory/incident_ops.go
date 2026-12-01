// Package main demonstrates Google ADK Go v2.8.0 session state scoping,
// EventActions.StateDelta, instruction templating, cross-session memory,
// versioned artifacts, and context compaction.
package main

import (
	"context"
	"fmt"
	"maps"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/loadartifactstool"
	"google.golang.org/adk/v2/tool/loadmemorytool"
	"google.golang.org/adk/v2/tool/preloadmemorytool"
	"google.golang.org/adk/v2/util/instructionutil"
)

// AppName identifies the incident-operations application across sessions,
// memory, and artifacts.
const AppName = "incident_ops"

// ServiceBundle groups the three ADK persistence services so callers can swap
// in-memory services for durable backends (e.g. session/database,
// memory/vertexai, artifact/gcsartifact) without modifying agent definitions.
type ServiceBundle struct {
	Session  session.Service
	Memory   memory.Service
	Artifact artifact.Service
}

// NewInMemoryServices constructs a hermetic in-memory ServiceBundle suitable
// for local runs and offline tests.
func NewInMemoryServices() ServiceBundle {
	return ServiceBundle{
		Session:  session.InMemoryService(),
		Memory:   memory.InMemoryService(),
		Artifact: artifact.InMemoryService(),
	}
}

// RecordTriageArgs defines the typed input schema for record_triage.
type RecordTriageArgs struct {
	IncidentID      string `json:"incident_id" jsonschema:"Incident identifier, e.g. INC-4021"`
	Severity        string `json:"severity" jsonschema:"Severity level (sev1, sev2, sev3)"`
	PreferredRegion string `json:"preferred_region,omitempty" jsonschema:"Optional user-scoped default GCP region"`
	PolicyVersion   string `json:"policy_version,omitempty" jsonschema:"Optional app-wide triage policy version"`
	TraceToken      string `json:"trace_token,omitempty" jsonschema:"Ephemeral per-invocation correlation token"`
	Summary         string `json:"summary" jsonschema:"Concise incident summary"`
	SaveUserRunbook bool   `json:"save_user_runbook,omitempty" jsonschema:"Also save a user-scoped runbook artifact"`
}

// RecordTriageResult reports the persisted state keys and artifact revision.
type RecordTriageResult struct {
	IncidentID       string `json:"incident_id"`
	ArtifactFileName string `json:"artifact_file_name"`
	ArtifactVersion  int64  `json:"artifact_version"`
	UserRunbookSaved bool   `json:"user_runbook_saved"`
}

// NewRecordTriageTool creates a functiontool that writes scoped session state
// keys (app:, user:, temp:, and session-local) and saves a versioned artifact.
func NewRecordTriageTool() (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "record_triage",
		Description: "Persists incident triage metadata across ADK state scopes and saves a versioned incident report artifact.",
	}, func(ctx agent.Context, args RecordTriageArgs) (RecordTriageResult, error) {
		if args.IncidentID == "" || args.Severity == "" {
			return RecordTriageResult{}, fmt.Errorf("incident_id and severity are required")
		}

		// Session-local keys stay confined to the active session ID.
		if err := ctx.State().Set("incident_id", args.IncidentID); err != nil {
			return RecordTriageResult{}, fmt.Errorf("set incident_id: %w", err)
		}
		if err := ctx.State().Set("incident_severity", args.Severity); err != nil {
			return RecordTriageResult{}, fmt.Errorf("set incident_severity: %w", err)
		}

		// app: keys span every user and every session under AppName.
		if args.PolicyVersion != "" {
			if err := ctx.State().Set(session.KeyPrefixApp+"policy_version", args.PolicyVersion); err != nil {
				return RecordTriageResult{}, fmt.Errorf("set app:policy_version: %w", err)
			}
		}

		// user: keys follow (AppName, UserID) across all sessions.
		if args.PreferredRegion != "" {
			if err := ctx.State().Set(session.KeyPrefixUser+"preferred_region", args.PreferredRegion); err != nil {
				return RecordTriageResult{}, fmt.Errorf("set user:preferred_region: %w", err)
			}
		}

		// temp: keys live only for the current invocation; AppendEvent strips
		// them from the persisted EventActions.StateDelta.
		if args.TraceToken != "" {
			if err := ctx.State().Set(session.KeyPrefixTemp+"trace_token", args.TraceToken); err != nil {
				return RecordTriageResult{}, fmt.Errorf("set temp:trace_token: %w", err)
			}
		}

		reportBody := fmt.Sprintf("# Incident %s (%s)\n\n%s\n", args.IncidentID, args.Severity, args.Summary)
		reportPart := &genai.Part{
			InlineData: &genai.Blob{
				MIMEType: "text/markdown",
				Data:     []byte(reportBody),
			},
		}
		const reportName = "incident-report.md"
		saveResp, err := ctx.Artifacts().Save(ctx, reportName, reportPart)
		if err != nil {
			return RecordTriageResult{}, fmt.Errorf("save artifact %s: %w", reportName, err)
		}

		userRunbookSaved := false
		if args.SaveUserRunbook {
			runbookPart := genai.NewPartFromText(fmt.Sprintf("Default triage checklist for %s (%s)", args.IncidentID, args.Severity))
			if _, err := ctx.Artifacts().Save(ctx, "user:runbook.txt", runbookPart); err != nil {
				return RecordTriageResult{}, fmt.Errorf("save user:runbook.txt: %w", err)
			}
			userRunbookSaved = true
		}

		return RecordTriageResult{
			IncidentID:       args.IncidentID,
			ArtifactFileName: reportName,
			ArtifactVersion:  saveResp.Version,
			UserRunbookSaved: userRunbookSaved,
		}, nil
	})
}

// NewTemplatedTriageAgent builds an LLM agent whose Instruction uses ADK's
// built-in {key}, {var?}, and {artifact.name?} state/artifact templating.
func NewTemplatedTriageAgent(llm model.LLM) (agent.Agent, error) {
	triageTool, err := NewRecordTriageTool()
	if err != nil {
		return nil, err
	}
	return llmagent.New(llmagent.Config{
		Name:        "incident_triage_agent",
		Description: "Triages cloud incidents using scoped session state and versioned report artifacts.",
		Model:       llm,
		Instruction: "You are an SRE triage assistant under policy {app:policy_version?}.\n" +
			"User primary region: {user:preferred_region?}.\n" +
			"Active incident: {incident_id?} (trace={temp:trace_token?}).\n" +
			"Template reference: {artifact.postmortem_template?}",
		Tools:     []tool.Tool{triageTool},
		OutputKey: "last_triage_reply",
	})
}

// NewInstructionProviderAgent demonstrates explicit state substitution inside
// an InstructionProvider using instructionutil.InjectSessionState.
func NewInstructionProviderAgent(llm model.LLM) (agent.Agent, error) {
	return llmagent.New(llmagent.Config{
		Name:        "dynamic_instruction_agent",
		Description: "Formats instructions dynamically via InstructionProvider + instructionutil.InjectSessionState.",
		Model:       llm,
		InstructionProvider: func(ctx agent.ReadonlyContext) (string, error) {
			tmpl := "Operator {user:preferred_region?} handling {incident_id?} under {app:policy_version?} (literal=${DO_NOT_EXPAND})."
			return instructionutil.InjectSessionState(ctx, tmpl)
		},
	})
}

// NewMemoryRecallAgent creates an agent equipped with either automatic
// preloading (preloadmemorytool) or on-demand search (loadmemorytool).
func NewMemoryRecallAgent(llm model.LLM, preload bool) (agent.Agent, error) {
	var memTool tool.Tool
	if preload {
		memTool = preloadmemorytool.New()
	} else {
		memTool = loadmemorytool.New()
	}
	return llmagent.New(llmagent.Config{
		Name:        "memory_recall_agent",
		Description: "Recalls prior cross-session incident history for the active user.",
		Model:       llm,
		Instruction: "Answer SRE questions using past incident context when relevant.",
		Tools:       []tool.Tool{memTool},
	})
}

// NewArtifactReaderAgent creates an agent wired with loadartifactstool so the
// model can inspect available artifact filenames and load them on demand.
func NewArtifactReaderAgent(llm model.LLM) (agent.Agent, error) {
	return llmagent.New(llmagent.Config{
		Name:        "artifact_reader_agent",
		Description: "Inspects versioned session and user artifacts via load_artifacts.",
		Model:       llm,
		Instruction: "Load relevant artifacts before answering questions about their contents.",
		Tools:       []tool.Tool{loadartifactstool.New()},
	})
}

// NewConfiguredRunner builds a runner.Runner wired with the provided services,
// AutoCreateSession enabled, and optional context compaction.
func NewConfiguredRunner(appName string, ag agent.Agent, services ServiceBundle, compCfg *compaction.Config) (*runner.Runner, error) {
	return runner.New(runner.Config{
		AppName:           appName,
		Agent:             ag,
		SessionService:    services.Session,
		MemoryService:     services.Memory,
		ArtifactService:   services.Artifact,
		AutoCreateSession: true,
		Compaction:        compCfg,
	})
}

// RunTurn executes one user turn on r, optionally applying an initial stateDelta
// via runner.WithStateDelta, and returns the final non-partial response text
// along with all yielded events.
func RunTurn(
	ctx context.Context,
	r *runner.Runner,
	userID, sessionID, text string,
	stateDelta map[string]any,
) (string, []*session.Event, error) {
	var opts []runner.RunOption
	if len(stateDelta) > 0 {
		opts = append(opts, runner.WithStateDelta(maps.Clone(stateDelta)))
	}

	var (
		events    []*session.Event
		finalText []string
	)
	msg := genai.NewContentFromText(text, genai.RoleUser)
	for ev, err := range r.Run(ctx, userID, sessionID, msg, agent.RunConfig{}, opts...) {
		if err != nil {
			return "", events, err
		}
		if ev == nil {
			continue
		}
		events = append(events, ev)
		if ev.IsFinalResponse() && ev.LLMResponse.Content != nil {
			for _, p := range ev.LLMResponse.Content.Parts {
				if p != nil && p.Text != "" {
					finalText = append(finalText, p.Text)
				}
			}
		}
	}
	return strings.Join(finalText, "\n"), events, nil
}
