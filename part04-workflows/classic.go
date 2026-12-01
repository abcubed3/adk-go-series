// Package main demonstrates classic composite workflow agents, ADK Go v2's
// graph orchestration engine, llmagent.Mode semantics, and agent delegation.
package main

import (
	"context"
	"fmt"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/exitlooptool"
)

// AppName identifies the Part 4 workflow orchestration examples.
const AppName = "release_orchestrator"

// NewClassicReviewPipeline builds a parallelagent fan-out nested inside a
// sequentialagent synthesizer. Each parallel reviewer executes on an isolated
// session branch (<parent>.<child>) and writes its OutputKey before the
// synthesizer reads {security_notes} and {latency_notes}.
func NewClassicReviewPipeline(secLLM, latLLM, synthLLM model.LLM) (agent.Agent, error) {
	secReviewer, err := llmagent.New(llmagent.Config{
		Name:        "security_reviewer",
		Description: "Audits release diffs for IAM and secret exposure risks.",
		Model:       secLLM,
		Instruction: "Audit the proposed change for security risks in 1-2 sentences.",
		OutputKey:   "security_notes",
	})
	if err != nil {
		return nil, fmt.Errorf("security_reviewer: %w", err)
	}

	latReviewer, err := llmagent.New(llmagent.Config{
		Name:        "latency_reviewer",
		Description: "Audits release diffs for tail-latency and pool exhaustion risks.",
		Model:       latLLM,
		Instruction: "Audit the proposed change for P99 latency risks in 1-2 sentences.",
		OutputKey:   "latency_notes",
	})
	if err != nil {
		return nil, fmt.Errorf("latency_reviewer: %w", err)
	}

	parallelFanOut, err := parallelagent.New(parallelagent.Config{
		AgentConfig: agent.Config{
			Name:        "parallel_reviewers",
			Description: "Runs security and latency reviewers concurrently.",
			SubAgents:   []agent.Agent{secReviewer, latReviewer},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("parallel_reviewers: %w", err)
	}

	synthesizer, err := llmagent.New(llmagent.Config{
		Name:        "release_synthesizer",
		Description: "Combines parallel review outputs into a release verdict.",
		Model:       synthLLM,
		Instruction: "Synthesize a final verdict from:\n- Security: {security_notes}\n- Latency: {latency_notes}",
		OutputKey:   "release_verdict",
	})
	if err != nil {
		return nil, fmt.Errorf("release_synthesizer: %w", err)
	}

	return sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:        "classic_review_pipeline",
			Description: "Parallel review fan-out followed by sequential synthesis.",
			SubAgents:   []agent.Agent{parallelFanOut, synthesizer},
		},
	})
}

// NewIterativeRefinementLoop builds a loopagent bounded by maxIterations that
// alternates between a drafter and a critic equipped with exitlooptool.New().
// When the critic invokes exit_loop, EventActions.Escalate stops the loop early.
func NewIterativeRefinementLoop(drafterLLM, criticLLM model.LLM, maxIterations uint) (agent.Agent, error) {
	exitTool, err := exitlooptool.New()
	if err != nil {
		return nil, fmt.Errorf("exitlooptool: %w", err)
	}

	drafter, err := llmagent.New(llmagent.Config{
		Name:        "changelog_drafter",
		Description: "Drafts or revises release notes.",
		Model:       drafterLLM,
		Instruction: "Write or refine the release note based on feedback: {critic_feedback?}",
		OutputKey:   "draft_notes",
	})
	if err != nil {
		return nil, fmt.Errorf("changelog_drafter: %w", err)
	}

	critic, err := llmagent.New(llmagent.Config{
		Name:        "changelog_critic",
		Description: "Reviews draft_notes and calls exit_loop once production-ready.",
		Model:       criticLLM,
		Instruction: "Review {draft_notes}. Call exit_loop if ready; otherwise provide concise critique.",
		Tools:       []tool.Tool{exitTool},
		OutputKey:   "critic_feedback",
	})
	if err != nil {
		return nil, fmt.Errorf("changelog_critic: %w", err)
	}

	return loopagent.New(loopagent.Config{
		AgentConfig: agent.Config{
			Name:        "refinement_loop",
			Description: "Iteratively refines release notes until critic escalates or MaxIterations is hit.",
			SubAgents:   []agent.Agent{drafter, critic},
		},
		MaxIterations: maxIterations,
	})
}

// RunSingleTurn executes a single prompt against ag using an in-memory runner
// and returns the final response text, all yielded events, and final session state.
func RunSingleTurn(ctx context.Context, ag agent.Agent, userID, sessionID, prompt string) (string, []*session.Event, session.State, error) {
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           AppName,
		Agent:             ag,
		SessionService:    svc,
		AutoCreateSession: true,
	})
	if err != nil {
		return "", nil, nil, err
	}

	var (
		events []*session.Event
		texts  []string
	)
	msg := genai.NewContentFromText(prompt, genai.RoleUser)
	for ev, err := range r.Run(ctx, userID, sessionID, msg, agent.RunConfig{}) {
		if err != nil {
			return "", events, nil, err
		}
		if ev == nil {
			continue
		}
		events = append(events, ev)
		if ev.IsFinalResponse() && ev.LLMResponse.Content != nil {
			for _, p := range ev.LLMResponse.Content.Parts {
				if p != nil && p.Text != "" {
					texts = append(texts, p.Text)
				}
			}
		}
	}

	resp, err := svc.Get(ctx, &session.GetRequest{
		AppName:   AppName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		return strings.Join(texts, "\n"), events, nil, err
	}
	return strings.Join(texts, "\n"), events, resp.Session.State(), nil
}
