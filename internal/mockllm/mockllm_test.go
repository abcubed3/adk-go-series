package mockllm_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"

	"github.com/abcubed3/adk-go-series/internal/mockllm"
)

func TestScriptedTextAndInspection(t *testing.T) {
	m := mockllm.New("test-model", mockllm.TextTurn("hello"), mockllm.TextTurn("world"))
	if got := m.Name(); got != "test-model" {
		t.Fatalf("Name() = %q, want %q", got, "test-model")
	}

	req1 := &model.LLMRequest{
		Model:    "test-model",
		Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
	}
	var gotTexts []string
	for resp, err := range m.GenerateContent(t.Context(), req1, false) {
		if err != nil {
			t.Fatalf("unexpected error on turn 1: %v", err)
		}
		gotTexts = append(gotTexts, resp.Content.Parts[0].Text)
	}
	if len(gotTexts) != 1 || gotTexts[0] != "hello" {
		t.Fatalf("turn 1 texts = %v, want [hello]", gotTexts)
	}

	// Mutate caller's slice to confirm mockllm cloned the request.
	req1.Contents = nil
	if m.LastRequest() == nil || len(m.LastRequest().Contents) != 1 {
		t.Fatalf("expected cloned request contents to be preserved")
	}

	for resp, err := range m.GenerateContent(t.Context(), &model.LLMRequest{Model: "test-model"}, false) {
		if err != nil {
			t.Fatalf("unexpected error on turn 2: %v", err)
		}
		if resp.Content.Parts[0].Text != "world" {
			t.Fatalf("turn 2 text = %q, want %q", resp.Content.Parts[0].Text, "world")
		}
	}

	if m.CallCount() != 2 || len(m.Requests()) != 2 {
		t.Fatalf("CallCount=%d len(Requests)=%d, want 2", m.CallCount(), len(m.Requests()))
	}

	// Exhausted script should return ErrNoMoreResponses.
	var exhaustedErr error
	for _, err := range m.GenerateContent(t.Context(), &model.LLMRequest{}, false) {
		exhaustedErr = err
	}
	if !errors.Is(exhaustedErr, mockllm.ErrNoMoreResponses) {
		t.Fatalf("exhausted error = %v, want %v", exhaustedErr, mockllm.ErrNoMoreResponses)
	}

	m.Reset()
	if m.CallCount() != 0 {
		t.Fatalf("after Reset CallCount=%d, want 0", m.CallCount())
	}
	for resp, err := range m.GenerateContent(t.Context(), &model.LLMRequest{}, false) {
		if err != nil {
			t.Fatalf("after Reset unexpected err: %v", err)
		}
		if resp.Content.Parts[0].Text != "hello" {
			t.Fatalf("after Reset text = %q, want %q", resp.Content.Parts[0].Text, "hello")
		}
	}
}

func TestStreamingChunks(t *testing.T) {
	m := mockllm.New("stream-model",
		mockllm.StreamTextTurn("Hello, ", "ADK ", "Go!"),
		mockllm.StreamTextTurn("non-", "stream"),
	)

	var partials []string
	var finals []string
	for resp, err := range m.GenerateContent(t.Context(), &model.LLMRequest{}, true) {
		if err != nil {
			t.Fatalf("stream error: %v", err)
		}
		if resp.Partial {
			partials = append(partials, resp.Content.Parts[0].Text)
		} else {
			if !resp.TurnComplete {
				t.Fatalf("expected final response TurnComplete=true")
			}
			finals = append(finals, resp.Content.Parts[0].Text)
		}
	}

	if strings.Join(partials, "") != "Hello, ADK Go!" || len(partials) != 3 {
		t.Fatalf("partials = %v, want 3 chunks summing to 'Hello, ADK Go!'", partials)
	}
	if len(finals) != 1 || finals[0] != "Hello, ADK Go!" {
		t.Fatalf("finals = %v, want ['Hello, ADK Go!']", finals)
	}

	// Non-streaming collapses chunks into one final response.
	var nonStreamCount int
	var nonStreamText string
	for resp, err := range m.GenerateContent(t.Context(), &model.LLMRequest{}, false) {
		if err != nil {
			t.Fatalf("non-stream error: %v", err)
		}
		nonStreamCount++
		if resp.Partial {
			t.Fatalf("expected Partial=false when stream=false")
		}
		nonStreamText = resp.Content.Parts[0].Text
	}
	if nonStreamCount != 1 || nonStreamText != "non-stream" {
		t.Fatalf("nonStreamCount=%d text=%q, want 1 and 'non-stream'", nonStreamCount, nonStreamText)
	}
}

func TestEndToEndRunnerWithFunctionToolAndSSE(t *testing.T) {
	type addArgs struct {
		A int `json:"a" jsonschema:"first integer"`
		B int `json:"b" jsonschema:"second integer"`
	}
	type addResult struct {
		Sum int `json:"sum"`
	}

	addTool, err := functiontool.New(functiontool.Config{
		Name:        "add",
		Description: "Add two integers",
	}, func(_ agent.Context, args addArgs) (addResult, error) {
		return addResult{Sum: args.A + args.B}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	llm := mockllm.New("mock-gemini",
		mockllm.ToolCallTurn("add", map[string]any{"a": 2, "b": 3}),
		mockllm.StreamTextTurn("The sum ", "is 5."),
	)

	ag, err := llmagent.New(llmagent.Config{
		Name:        "math_agent",
		Description: "Adds numbers",
		Instruction: "Use the add tool.",
		Model:       llm,
		Tools:       []tool.Tool{addTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}

	r, err := runner.NewInMemory("test_app", ag)
	if err != nil {
		t.Fatalf("runner.NewInMemory: %v", err)
	}

	var partialTexts []string
	var finalTexts []string
	userMsg := genai.NewContentFromText("What is 2 + 3?", genai.RoleUser)
	for ev, err := range r.Run(t.Context(), "user-1", "sess-1", userMsg, agent.RunConfig{
		StreamingMode: agent.StreamingModeSSE,
	}) {
		if err != nil {
			t.Fatalf("runner.Run error: %v", err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.Text == "" {
				continue
			}
			if ev.Partial {
				partialTexts = append(partialTexts, p.Text)
			} else if ev.IsFinalResponse() {
				finalTexts = append(finalTexts, p.Text)
			}
		}
	}

	if llm.CallCount() != 2 {
		t.Fatalf("llm.CallCount() = %d, want 2", llm.CallCount())
	}
	if strings.Join(partialTexts, "") != "The sum is 5." {
		t.Fatalf("partialTexts = %v, want 'The sum is 5.'", partialTexts)
	}
	if len(finalTexts) != 1 || finalTexts[0] != "The sum is 5." {
		t.Fatalf("finalTexts = %v, want ['The sum is 5.']", finalTexts)
	}
}

func TestErrorTurnAndCancelledContext(t *testing.T) {
	wantErr := errors.New("upstream 429")
	m := mockllm.New("", mockllm.ErrorTurn(wantErr))

	var gotErr error
	for _, err := range m.GenerateContent(t.Context(), &model.LLMRequest{}, false) {
		gotErr = err
	}
	if !errors.Is(gotErr, wantErr) {
		t.Fatalf("gotErr = %v, want %v", gotErr, wantErr)
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	var cancelErr error
	for _, err := range m.GenerateContent(ctx, &model.LLMRequest{}, false) {
		cancelErr = err
	}
	if !errors.Is(cancelErr, context.Canceled) {
		t.Fatalf("cancelErr = %v, want context.Canceled", cancelErr)
	}
}

func TestConcurrentDynamicRace(t *testing.T) {
	m := mockllm.NewDynamic("concurrent-mock", func(_ context.Context, req *model.LLMRequest, _ bool) (*mockllm.Turn, error) {
		msg := ""
		if len(req.Contents) > 0 && len(req.Contents[0].Parts) > 0 {
			msg = req.Contents[0].Parts[0].Text
		}
		turn := mockllm.TextTurn("echo:" + msg)
		return &turn, nil
	})

	const workers = 16
	var wg sync.WaitGroup
	wg.Add(workers)
	errs := make(chan error, workers)

	for i := range workers {
		go func(id int) {
			defer wg.Done()
			req := &model.LLMRequest{
				Contents: []*genai.Content{genai.NewContentFromText(fmt.Sprintf("w%d", id), genai.RoleUser)},
			}
			for resp, err := range m.GenerateContent(context.Background(), req, false) {
				if err != nil {
					errs <- err
					return
				}
				want := fmt.Sprintf("echo:w%d", id)
				if resp.Content.Parts[0].Text != want {
					errs <- fmt.Errorf("got %q, want %q", resp.Content.Parts[0].Text, want)
					return
				}
			}
		}(i)
	}
	wg.Wait()
	close(errs)

	for err := range errs {
		t.Fatal(err)
	}
	if m.CallCount() != workers {
		t.Fatalf("CallCount() = %d, want %d", m.CallCount(), workers)
	}
}
