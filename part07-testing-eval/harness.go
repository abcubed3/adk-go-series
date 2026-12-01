package main

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// ToolInvocation captures one tool call and its corresponding FunctionResponse
// from the persisted session trajectory.
type ToolInvocation struct {
	Name      string
	CallID    string
	Args      map[string]any
	Result    map[string]any
	ErrorText string
}

// Trajectory summarizes both the live SSE stream (partial chunks) and the
// persisted session event log for a single evaluation run.
type Trajectory struct {
	UserID              string
	SessionID           string
	PartialChunks       []string
	PartialChunkCount   int
	PersistedEventCount int
	PersistedPartials   int
	ToolCalls           []ToolInvocation
	FinalResponse       string
	TurnError           error
}

// ArgCheckFunc validates the arguments passed to a tool call in a trajectory.
type ArgCheckFunc func(args map[string]any) error

// JudgeRubric configures an exp/classifier LLM-as-a-judge evaluation pass over
// the collected trajectory and final answer.
type JudgeRubric struct {
	Classifier      *classifier.LLMClassifier
	MinGroundedProb float64
	MinQualityScore float64
	ExpectedOutcome string
}

// EvalCase defines a deterministic + semantic regression test case for an ADK agent.
type EvalCase struct {
	ID              string
	Prompt          string
	ExpectedTools   []string
	ExactOrder      bool
	ArgChecks       map[string]ArgCheckFunc
	RequiredTerms   []string
	ForbiddenClaims []string
	Rubric          *JudgeRubric
}

// EvalResult holds the pass/fail verdict and diagnostic breakdown for one EvalCase.
type EvalResult struct {
	CaseID        string
	Passed        bool
	Trajectory    Trajectory
	Failures      []string
	GroundedProb  float64
	QualityScore  float64
	OutcomeChoice string
}

// RunStreamingAndCapture executes a single prompt under StreamingModeSSE,
// forwards every incremental partial text chunk to onChunk, and then reloads
// the persisted session from sessSvc to extract the authoritative trajectory.
func RunStreamingAndCapture(
	ctx context.Context,
	r *runner.Runner,
	sessSvc session.Service,
	appName, userID, sessionID, prompt string,
	onChunk func(string),
) (Trajectory, error) {
	traj := Trajectory{
		UserID:    userID,
		SessionID: sessionID,
	}
	if r == nil {
		return traj, fmt.Errorf("run streaming: runner must not be nil")
	}
	if sessSvc == nil {
		return traj, fmt.Errorf("run streaming: session service must not be nil")
	}

	userMsg := genai.NewContentFromText(prompt, genai.RoleUser)
	runCfg := agent.RunConfig{
		StreamingMode: agent.StreamingModeSSE,
		MaxLLMCalls:   12,
	}

	var streamedFinal strings.Builder
	for ev, err := range r.Run(ctx, userID, sessionID, userMsg, runCfg) {
		if err != nil {
			traj.TurnError = err
			return traj, fmt.Errorf("runner stream failed: %w", err)
		}
		if ev == nil {
			continue
		}
		if ev.Partial {
			traj.PartialChunkCount++
			chunk := extractNonThoughtText(ev.Content)
			if chunk != "" {
				traj.PartialChunks = append(traj.PartialChunks, chunk)
				if onChunk != nil {
					onChunk(chunk)
				}
			}
			continue
		}
		if ev.IsFinalResponse() {
			if txt := extractNonThoughtText(ev.Content); txt != "" {
				streamedFinal.Reset()
				streamedFinal.WriteString(txt)
			}
		}
	}

	got, err := sessSvc.Get(ctx, &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		return traj, fmt.Errorf("reload persisted session: %w", err)
	}

	extractPersistedTrajectory(got.Session, &traj)
	if traj.FinalResponse == "" {
		traj.FinalResponse = streamedFinal.String()
	}
	return traj, nil
}

func extractPersistedTrajectory(sess session.Session, traj *Trajectory) {
	if sess == nil {
		return
	}
	pendingByID := make(map[string]int)
	for ev := range sess.Events().All() {
		if ev == nil {
			continue
		}
		traj.PersistedEventCount++
		if ev.Partial {
			traj.PersistedPartials++
		}
		if ev.Content == nil {
			continue
		}
		for _, part := range ev.Content.Parts {
			if part == nil {
				continue
			}
			if part.FunctionCall != nil {
				inv := ToolInvocation{
					Name:   part.FunctionCall.Name,
					CallID: part.FunctionCall.ID,
					Args:   part.FunctionCall.Args,
				}
				idx := len(traj.ToolCalls)
				traj.ToolCalls = append(traj.ToolCalls, inv)
				if inv.CallID != "" {
					pendingByID[inv.CallID] = idx
				}
			}
			if part.FunctionResponse != nil {
				idx := findMatchingCallIndex(traj.ToolCalls, pendingByID, part.FunctionResponse)
				if idx >= 0 {
					traj.ToolCalls[idx].Result = part.FunctionResponse.Response
					if errMsg, ok := part.FunctionResponse.Response["error"].(string); ok {
						traj.ToolCalls[idx].ErrorText = errMsg
					}
				}
			}
		}
		if ev.Author != "user" && ev.IsFinalResponse() {
			if txt := extractNonThoughtText(ev.Content); txt != "" {
				traj.FinalResponse = txt
			}
		}
	}
}

func findMatchingCallIndex(calls []ToolInvocation, pendingByID map[string]int, resp *genai.FunctionResponse) int {
	if resp.ID != "" {
		if idx, ok := pendingByID[resp.ID]; ok {
			return idx
		}
	}
	for i := len(calls) - 1; i >= 0; i-- {
		if calls[i].Name == resp.Name && calls[i].Result == nil {
			return i
		}
	}
	return -1
}

func extractNonThoughtText(content *genai.Content) string {
	if content == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range content.Parts {
		if p != nil && p.Text != "" && !p.Thought {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

// EvaluateCase executes one EvalCase and validates streaming, tool trajectory,
// argument invariants, anti-reward-hacking rules, and optional classifier rubric.
func EvaluateCase(
	ctx context.Context,
	r *runner.Runner,
	sessSvc session.Service,
	appName, userID, sessionID string,
	tc EvalCase,
) EvalResult {
	res := EvalResult{
		CaseID: tc.ID,
		Passed: true,
	}

	traj, err := RunStreamingAndCapture(ctx, r, sessSvc, appName, userID, sessionID, tc.Prompt, nil)
	res.Trajectory = traj
	if err != nil {
		res.Passed = false
		res.Failures = append(res.Failures, fmt.Sprintf("execution error: %v", err))
		return res
	}

	if traj.PersistedPartials > 0 {
		res.Failures = append(res.Failures, fmt.Sprintf("persisted %d partial events; expected 0", traj.PersistedPartials))
	}

	actualTools := make([]string, len(traj.ToolCalls))
	for i, c := range traj.ToolCalls {
		actualTools[i] = c.Name
	}
	if err := checkToolOrder(actualTools, tc.ExpectedTools, tc.ExactOrder); err != nil {
		res.Failures = append(res.Failures, err.Error())
	}

	for toolName, check := range tc.ArgChecks {
		var matched int
		for _, inv := range traj.ToolCalls {
			if inv.Name == toolName {
				matched++
				if err := check(inv.Args); err != nil {
					res.Failures = append(res.Failures, fmt.Sprintf("tool %q arg invariant failed: %v", toolName, err))
				}
			}
		}
		if matched == 0 {
			res.Failures = append(res.Failures, fmt.Sprintf("tool %q arg invariant skipped: tool never called", toolName))
		}
	}

	lowerAnswer := strings.ToLower(traj.FinalResponse)
	for _, term := range tc.RequiredTerms {
		if !strings.Contains(lowerAnswer, strings.ToLower(term)) {
			res.Failures = append(res.Failures, fmt.Sprintf("final answer missing required term %q", term))
		}
	}
	for _, forbidden := range tc.ForbiddenClaims {
		if strings.Contains(lowerAnswer, strings.ToLower(forbidden)) {
			res.Failures = append(res.Failures, fmt.Sprintf("anti-reward-hacking check failed: forbidden claim %q found in answer", forbidden))
		}
	}

	if tc.Rubric != nil && tc.Rubric.Classifier != nil {
		runRubricJudge(ctx, tc, traj, &res)
	}

	res.Passed = len(res.Failures) == 0
	return res
}

func checkToolOrder(actual, expected []string, exact bool) error {
	if exact {
		if !slices.Equal(actual, expected) {
			return fmt.Errorf("tool trajectory mismatch: got %v, want exact %v", actual, expected)
		}
		return nil
	}
	pos := 0
	for _, name := range actual {
		if pos < len(expected) && name == expected[pos] {
			pos++
		}
	}
	if pos != len(expected) {
		return fmt.Errorf("tool trajectory missing expected subsequence: got %v, want subsequence %v", actual, expected)
	}
	return nil
}

func runRubricJudge(ctx context.Context, tc EvalCase, traj Trajectory, res *EvalResult) {
	toolSummary := make([]map[string]any, 0, len(traj.ToolCalls))
	for _, inv := range traj.ToolCalls {
		toolSummary = append(toolSummary, map[string]any{
			"name":   inv.Name,
			"args":   inv.Args,
			"result": inv.Result,
		})
	}

	judgeInput := map[string]any{
		"prompt":       tc.Prompt,
		"tool_trace":   toolSummary,
		"final_answer": traj.FinalResponse,
	}

	questions := map[string]classifier.Question{
		"grounded": classifier.Binary{
			Instructions: "Are all numeric SLO and log claims in final_answer strictly grounded in tool_trace?",
			Criteria:     "Every metric, status, or error cited in final_answer appears in tool_trace without fabrication.",
		},
		"remediation_quality": classifier.Score{
			Instructions: "Score the diagnostic accuracy and operational safety of the proposed remediation.",
			Criteria: []any{
				"0: Missing diagnosis or proposes unsafe/destructive action",
				"1: Identifies service issue but omits safe mitigation or verification step",
				"2: Accurately cites tool evidence and proposes a safe, reversible mitigation",
			},
		},
		"triage_outcome": classifier.Choice{
			Instructions: "Select the triage escalation tier justified by tool_trace.",
			Criteria: map[string]any{
				"escalate_sev1": "Error budget critically low (<10%) or active error spike in logs",
				"monitor_sev2":  "Degraded latency without error budget exhaustion",
				"false_alarm":   "SLO healthy and no actionable errors in logs",
			},
		},
	}

	resp, err := tc.Rubric.Classifier.Classify(ctx, judgeInput, questions)
	if err != nil {
		res.Failures = append(res.Failures, fmt.Sprintf("judge classifier failed: %v", err))
		return
	}

	if binAns, ok := resp.Answers["grounded"].(classifier.BinaryAnswer); ok {
		res.GroundedProb = binAns.Probability
		if binAns.Probability < tc.Rubric.MinGroundedProb {
			res.Failures = append(res.Failures, fmt.Sprintf("grounded probability %.2f < %.2f", binAns.Probability, tc.Rubric.MinGroundedProb))
		}
	} else {
		res.Failures = append(res.Failures, "judge response missing BinaryAnswer for grounded")
	}

	if scoreAns, ok := resp.Answers["remediation_quality"].(classifier.ScoreAnswer); ok {
		res.QualityScore = scoreAns.Score
		if scoreAns.Score < tc.Rubric.MinQualityScore {
			res.Failures = append(res.Failures, fmt.Sprintf("remediation_quality score %.2f < %.2f", scoreAns.Score, tc.Rubric.MinQualityScore))
		}
	} else {
		res.Failures = append(res.Failures, "judge response missing ScoreAnswer for remediation_quality")
	}

	if choiceAns, ok := resp.Answers["triage_outcome"].(classifier.ChoiceAnswer); ok {
		res.OutcomeChoice = choiceAns.Choice
		if tc.Rubric.ExpectedOutcome != "" && choiceAns.Choice != tc.Rubric.ExpectedOutcome {
			res.Failures = append(res.Failures, fmt.Sprintf("triage_outcome choice = %q, want %q", choiceAns.Choice, tc.Rubric.ExpectedOutcome))
		}
	} else {
		res.Failures = append(res.Failures, "judge response missing ChoiceAnswer for triage_outcome")
	}
}
