package main

import (
	"encoding/json"
	"fmt"
	"sync/atomic"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/workflow"
)

// ScaleClusterArgs defines arguments for the declarative confirmation tool.
type ScaleClusterArgs struct {
	Cluster        string `json:"cluster" jsonschema:"target Kubernetes cluster"`
	Env            string `json:"env" jsonschema:"environment such as staging or prod"`
	TargetReplicas int    `json:"target_replicas" jsonschema:"desired replica count"`
}

// ScaleClusterResult reports the outcome of scaling a cluster.
type ScaleClusterResult struct {
	Cluster        string `json:"cluster"`
	Env            string `json:"env"`
	TargetReplicas int    `json:"target_replicas"`
	Status         string `json:"status"`
}

// BreakglassArgs defines arguments for the imperative confirmation tool.
type BreakglassArgs struct {
	Service          string `json:"service" jsonschema:"target service name"`
	RequestedMinutes int    `json:"requested_minutes" jsonschema:"requested breakglass access duration in minutes"`
}

// BreakglassApprovalPayload represents the structured confirmation payload
// supplied by a human reviewer when approving adk_request_confirmation.
type BreakglassApprovalPayload struct {
	ApprovedMinutes int    `json:"approved_minutes"`
	Reviewer        string `json:"reviewer"`
}

// BreakglassResult reports the final breakglass grant after human approval.
type BreakglassResult struct {
	Service        string `json:"service"`
	GrantedMinutes int    `json:"granted_minutes"`
	Reviewer       string `json:"reviewer"`
	Status         string `json:"status"`
}

// MaintenanceQueryArgs defines arguments for a tool guarded by BeforeToolCallback.
type MaintenanceQueryArgs struct {
	SQL string `json:"sql" jsonschema:"read-only diagnostic SQL query"`
}

// MaintenanceQueryResult returns diagnostic query rows.
type MaintenanceQueryResult struct {
	Rows int `json:"rows"`
}

// QuotaCheckArgs defines arguments for a transiently failing tool used to verify
// retryandreflect recovery.
type QuotaCheckArgs struct {
	Region string `json:"region" jsonschema:"Google Cloud region"`
}

// QuotaCheckResult returns remaining regional quota.
type QuotaCheckResult struct {
	Region    string `json:"region"`
	Remaining int    `json:"remaining"`
}

// NewScaleClusterTool demonstrates declarative HITL confirmation using
// functiontool.Config.RequireConfirmationProvider: staging runs immediately,
// while prod or high-replica scaling triggers adk_request_confirmation.
func NewScaleClusterTool(execCount *atomic.Int32) (tool.Tool, error) {
	return functiontool.New(
		functiontool.Config{
			Name:        "scale_cluster",
			Description: "Scales a cluster to target_replicas.",
			RequireConfirmationProvider: func(args ScaleClusterArgs) bool {
				return args.Env == "prod" || args.TargetReplicas > 5
			},
		},
		func(_ agent.Context, args ScaleClusterArgs) (ScaleClusterResult, error) {
			if execCount != nil {
				execCount.Add(1)
			}
			return ScaleClusterResult{
				Cluster:        args.Cluster,
				Env:            args.Env,
				TargetReplicas: args.TargetReplicas,
				Status:         "scaled",
			}, nil
		},
	)
}

// NewBreakglassTool demonstrates imperative HITL confirmation inside a tool
// handler via ctx.ToolConfirmation(), ctx.RequestConfirmation(), and
// tool.ErrConfirmationRequired, allowing structured payload overrides on resume.
func NewBreakglassTool() (tool.Tool, error) {
	return functiontool.New(
		functiontool.Config{
			Name:        "grant_breakglass",
			Description: "Requests time-boxed breakglass production access with human approval.",
		},
		func(ctx agent.Context, args BreakglassArgs) (BreakglassResult, error) {
			if args.RequestedMinutes <= 0 {
				return BreakglassResult{}, fmt.Errorf("requested_minutes must be positive, got %d", args.RequestedMinutes)
			}

			conf := ctx.ToolConfirmation()
			if conf == nil {
				if err := ctx.RequestConfirmation(
					fmt.Sprintf("Approve breakglass access to %s for up to %d minutes?", args.Service, args.RequestedMinutes),
					BreakglassApprovalPayload{ApprovedMinutes: args.RequestedMinutes},
				); err != nil {
					return BreakglassResult{}, err
				}
				ctx.Actions().SkipSummarization = true
				return BreakglassResult{}, fmt.Errorf("breakglass %q: %w", args.Service, tool.ErrConfirmationRequired)
			}

			if !conf.Confirmed {
				return BreakglassResult{}, fmt.Errorf("breakglass %q: %w", args.Service, tool.ErrConfirmationRejected)
			}

			approvedMinutes := args.RequestedMinutes
			reviewer := "oncall-approver"
			if conf.Payload != nil {
				raw, err := json.Marshal(conf.Payload)
				if err != nil {
					return BreakglassResult{}, fmt.Errorf("marshal confirmation payload: %w", err)
				}
				var p BreakglassApprovalPayload
				if err := json.Unmarshal(raw, &p); err != nil {
					return BreakglassResult{}, fmt.Errorf("unmarshal confirmation payload: %w", err)
				}
				if p.ApprovedMinutes > 0 {
					approvedMinutes = min(p.ApprovedMinutes, args.RequestedMinutes)
				}
				if p.Reviewer != "" {
					reviewer = p.Reviewer
				}
			}

			return BreakglassResult{
				Service:        args.Service,
				GrantedMinutes: approvedMinutes,
				Reviewer:       reviewer,
				Status:         "granted",
			}, nil
		},
	)
}

// NewMaintenanceQueryTool creates a diagnostic query tool protected by the
// guardrail plugin's BeforeToolCallback.
func NewMaintenanceQueryTool(execCount *atomic.Int32) (tool.Tool, error) {
	return functiontool.New(
		functiontool.Config{
			Name:        "run_maintenance_query",
			Description: "Runs a read-only diagnostic query against the ops replica.",
		},
		func(_ agent.Context, _ MaintenanceQueryArgs) (MaintenanceQueryResult, error) {
			if execCount != nil {
				execCount.Add(1)
			}
			return MaintenanceQueryResult{Rows: 3}, nil
		},
	)
}

// NewFlakyQuotaTool creates a tool that fails on its first call and succeeds on
// subsequent calls, demonstrating retryandreflect recovery.
func NewFlakyQuotaTool(attempts *atomic.Int32) (tool.Tool, error) {
	return functiontool.New(
		functiontool.Config{
			Name:        "check_regional_quota",
			Description: "Checks remaining compute quota in a GCP region.",
		},
		func(_ agent.Context, args QuotaCheckArgs) (QuotaCheckResult, error) {
			n := attempts.Add(1)
			if n == 1 {
				return QuotaCheckResult{}, fmt.Errorf("transient quota backend timeout for %s", args.Region)
			}
			return QuotaCheckResult{Region: args.Region, Remaining: 128}, nil
		},
	)
}

// NewOperationsAgent builds an LLMAgent equipped with HITL and guardrail-protected tools.
func NewOperationsAgent(m model.LLM, tools []tool.Tool) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new operations agent: model must not be nil")
	}
	return llmagent.New(llmagent.Config{
		Name:        "ops_guardrail_agent",
		Description: "Executes guarded infrastructure operations with human-in-the-loop approvals.",
		Model:       m,
		Instruction: "You are a cautious Cloud SRE assistant. Execute requested operations via tools " +
			"and respect confirmation gates and guardrails.",
		Tools: tools,
	})
}

// NewReleaseApprovalWorkflow demonstrates ADK's durable workflow pause/resume
// HITL mechanism (adk_request_input + workflow.ResumeOrRequestInput + RerunOnResume).
func NewReleaseApprovalWorkflow() (agent.Agent, error) {
	prepare := workflow.NewFunctionNode("prepare_rollout",
		func(_ agent.Context, input any) (map[string]any, error) {
			releaseTag := "v2.8.0-rc1"
			if c, ok := input.(*genai.Content); ok && len(c.Parts) > 0 && c.Parts[0].Text != "" {
				releaseTag = c.Parts[0].Text
			} else if s, ok := input.(string); ok && s != "" {
				releaseTag = s
			}
			return map[string]any{
				"release": releaseTag,
				"canary":  "10%",
			}, nil
		},
		workflow.NodeConfig{},
	)

	// Re-entrant HITL node: pauses with adk_request_input on pass 1, then returns
	// the human's structured response when the workflow resumes on pass 2.
	awaitCAB := workflow.NewEmittingFunctionNode[map[string]any, map[string]any]("await_cab_approval",
		func(ctx agent.Context, plan map[string]any, emit func(*session.Event) error) (map[string]any, error) {
			reply, err := workflow.ResumeOrRequestInput(ctx, emit, session.RequestInput{
				InterruptID: "cab_approval-" + ctx.InvocationID(),
				Message:     fmt.Sprintf("Approve canary rollout %v?", plan["release"]),
				Payload:     plan,
				ResponseSchema: &jsonschema.Schema{
					Type: "object",
					Properties: map[string]*jsonschema.Schema{
						"approved": {Type: "boolean"},
						"approver": {Type: "string"},
					},
					Required: []string{"approved", "approver"},
				},
			})
			if err != nil {
				return nil, err
			}

			decision, ok := reply.(map[string]any)
			if !ok {
				return nil, fmt.Errorf("unexpected CAB response type %T", reply)
			}
			return map[string]any{
				"release":  plan["release"],
				"approved": decision["approved"],
				"approver": decision["approver"],
			}, nil
		},
		workflow.NodeConfig{RerunOnResume: new(true)},
	)

	execute := workflow.NewFunctionNode("execute_rollout",
		func(_ agent.Context, decision map[string]any) (map[string]any, error) {
			approved, _ := decision["approved"].(bool)
			status := "aborted"
			if approved {
				status = "deployed"
			}
			return map[string]any{
				"release":  decision["release"],
				"approver": decision["approver"],
				"status":   status,
			}, nil
		},
		workflow.NodeConfig{},
	)

	return workflowagent.New(workflowagent.Config{
		Name:        "release_approval_workflow",
		Description: "Durable change-management workflow pausing for CAB approval via adk_request_input.",
		Edges:       workflow.Chain(workflow.Start, prepare, awaitCAB, execute),
	})
}
