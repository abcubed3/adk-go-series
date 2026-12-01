package main

import (
	"fmt"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// NewPeerTransferCoordinator builds a ModeChat root coordinator with ModeChat
// peer SubAgents. When the coordinator calls transfer_to_agent, ADK hands
// conversation control to the target peer within the same session.
func NewPeerTransferCoordinator(rootLLM, billingLLM, infraLLM model.LLM) (agent.Agent, error) {
	billingAgent, err := llmagent.New(llmagent.Config{
		Name:        "billing_specialist",
		Description: "Handles GCP billing, quota, and CUD questions.",
		Model:       billingLLM,
		Mode:        llmagent.ModeChat,
		Instruction: "Answer billing questions directly.",
	})
	if err != nil {
		return nil, fmt.Errorf("billing_specialist: %w", err)
	}

	infraAgent, err := llmagent.New(llmagent.Config{
		Name:        "infra_specialist",
		Description: "Handles GKE, Cloud Run, and Spanner topology questions.",
		Model:       infraLLM,
		Mode:        llmagent.ModeChat,
		Instruction: "Answer infrastructure questions directly.",
	})
	if err != nil {
		return nil, fmt.Errorf("infra_specialist: %w", err)
	}

	return llmagent.New(llmagent.Config{
		Name:        "support_router",
		Description: "Routes user inquiries to billing or infrastructure specialists.",
		Model:       rootLLM,
		Mode:        llmagent.ModeChat,
		Instruction: "Transfer billing inquiries to billing_specialist and infra inquiries to infra_specialist.",
		SubAgents:   []agent.Agent{billingAgent, infraAgent},
	})
}

// NewAgentToolCoordinator wraps a structured specialist agent via agenttool.New.
// Unlike SubAgents peer transfer, agenttool invokes the specialist in an
// isolated child session and returns its JSON result to the parent coordinator.
func NewAgentToolCoordinator(rootLLM, estimatorLLM model.LLM) (agent.Agent, error) {
	estimator, err := llmagent.New(llmagent.Config{
		Name:        "slo_estimator",
		Description: "Computes an SLO risk tier for a deployment change.",
		Model:       estimatorLLM,
		Mode:        llmagent.ModeSingleTurn,
		Instruction: "Return JSON with tier and rationale.",
		OutputSchema: &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"tier":      {Type: genai.TypeString},
				"rationale": {Type: genai.TypeString},
			},
			Required: []string{"tier", "rationale"},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("slo_estimator: %w", err)
	}

	return llmagent.New(llmagent.Config{
		Name:        "release_coordinator",
		Description: "Coordinates release checks using slo_estimator as an AgentTool.",
		Model:       rootLLM,
		Mode:        llmagent.ModeChat,
		Instruction: "Call slo_estimator before issuing a release recommendation.",
		Tools: []tool.Tool{
			agenttool.New(estimator, &agenttool.Config{SkipSummarization: false}),
		},
	})
}

// NewTaskModeCoordinator builds a ModeChat coordinator with a ModeTask
// sub-agent. ADK automatically installs finish_task on the ModeTask sub-agent
// and a task tool named after the sub-agent on the coordinator, ensuring
// OutputKey is populated when finish_task runs.
func NewTaskModeCoordinator(coordLLM, taskLLM model.LLM, outputKey string) (agent.Agent, error) {
	taskSub, err := llmagent.New(llmagent.Config{
		Name:        "compliance_checker",
		Description: "Collects compliance evidence and finishes with finish_task.",
		Model:       taskLLM,
		Mode:        llmagent.ModeTask,
		Instruction: "Gather compliance checks and call finish_task.",
		OutputKey:   outputKey,
	})
	if err != nil {
		return nil, fmt.Errorf("compliance_checker: %w", err)
	}

	return llmagent.New(llmagent.Config{
		Name:        "compliance_coordinator",
		Description: "Delegates compliance work to the ModeTask sub-agent.",
		Model:       coordLLM,
		Mode:        llmagent.ModeChat,
		Instruction: "Delegate compliance verification to compliance_checker.",
		SubAgents:   []agent.Agent{taskSub},
	})
}
