// Package mockllm provides a deterministic, offline implementation of ADK's
// model.LLM interface for hermetic unit and integration tests across the
// ADK Go blog series examples.
package mockllm

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"maps"
	"slices"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// ErrNoMoreResponses is returned when all scripted turns have been consumed
// and no fallback Handler is configured.
var ErrNoMoreResponses = errors.New("mockllm: no scripted responses remaining")

// ToolCall describes a single function call emitted by a scripted turn.
type ToolCall struct {
	ID   string
	Name string
	Args map[string]any
}

// Turn defines the scripted outcome of a single GenerateContent invocation.
type Turn struct {
	// Response is returned directly when set (for non-streaming or final chunk).
	Response *model.LLMResponse
	// Chunks are yielded sequentially with Partial=true when stream=true, followed
	// by an aggregated non-partial final response. When stream=false, Chunks are
	// concatenated into a single non-partial response.
	Chunks []string
	// Err, if non-nil, is yielded as an error from GenerateContent.
	Err error
}

// Handler dynamically produces a Turn from an incoming LLMRequest.
type Handler func(ctx context.Context, req *model.LLMRequest, stream bool) (*Turn, error)

// TextTurn creates a scripted turn that returns a plain model text reply.
func TextTurn(text string) Turn {
	return Turn{
		Response: &model.LLMResponse{
			Content:      genai.NewContentFromText(text, genai.RoleModel),
			FinishReason: genai.FinishReasonStop,
			TurnComplete: true,
		},
	}
}

// StreamTextTurn creates a scripted turn that streams text chunks when
// stream=true (emitting Partial=true per chunk and a final Partial=false,
// TurnComplete=true aggregated response) and returns the full concatenated text
// when stream=false.
func StreamTextTurn(chunks ...string) Turn {
	return Turn{Chunks: slices.Clone(chunks)}
}

// ToolCallTurn creates a scripted turn that emits a single genai.FunctionCall.
func ToolCallTurn(name string, args map[string]any) Turn {
	return ToolCallsTurn(ToolCall{Name: name, Args: args})
}

// ToolCallsTurn creates a scripted turn that emits one or more FunctionCalls.
func ToolCallsTurn(calls ...ToolCall) Turn {
	parts := make([]*genai.Part, 0, len(calls))
	for _, c := range calls {
		parts = append(parts, &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   c.ID,
				Name: c.Name,
				Args: maps.Clone(c.Args),
			},
		})
	}
	return Turn{
		Response: &model.LLMResponse{
			Content: &genai.Content{
				Role:  genai.RoleModel,
				Parts: parts,
			},
			FinishReason: genai.FinishReasonStop,
			TurnComplete: true,
		},
	}
}

// ResponseTurn wraps a custom *model.LLMResponse as a scripted turn.
func ResponseTurn(resp *model.LLMResponse) Turn {
	return Turn{Response: resp}
}

// ErrorTurn creates a scripted turn that yields err.
func ErrorTurn(err error) Turn {
	return Turn{Err: err}
}

// Model is a deterministic, thread-safe mock implementation of model.LLM.
type Model struct {
	name     string
	mu       sync.Mutex
	turns    []Turn
	cursor   int
	callSeq  int
	requests []*model.LLMRequest
	handler  Handler
}

var _ model.LLM = (*Model)(nil)

// New creates a new scripted mock Model with the given model name and turns.
func New(name string, turns ...Turn) *Model {
	if name == "" {
		name = "mock-gemini"
	}
	return &Model{
		name:  name,
		turns: slices.Clone(turns),
	}
}

// NewDynamic creates a mock Model backed by a dynamic Handler function.
func NewDynamic(name string, handler Handler) *Model {
	if name == "" {
		name = "mock-gemini"
	}
	return &Model{
		name:    name,
		handler: handler,
	}
}

// Name implements model.LLM.
func (m *Model) Name() string {
	return m.name
}

// GenerateContent implements model.LLM.
func (m *Model) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if err := ctx.Err(); err != nil {
			yield(nil, err)
			return
		}

		reqCopy := cloneRequest(req)

		m.mu.Lock()
		m.requests = append(m.requests, reqCopy)
		var turn *Turn
		var hasTurn bool
		if m.cursor < len(m.turns) {
			t := m.turns[m.cursor]
			turn = &t
			m.cursor++
			hasTurn = true
		}
		handler := m.handler
		m.mu.Unlock()

		if !hasTurn {
			if handler == nil {
				yield(nil, fmt.Errorf("%w (model=%s, calls=%d)", ErrNoMoreResponses, m.name, m.CallCount()))
				return
			}
			dynamicTurn, err := handler(ctx, reqCopy, stream)
			if err != nil {
				yield(nil, err)
				return
			}
			if dynamicTurn == nil {
				yield(nil, fmt.Errorf("%w: dynamic handler returned nil turn", ErrNoMoreResponses))
				return
			}
			turn = dynamicTurn
		}

		if turn.Err != nil {
			yield(nil, turn.Err)
			return
		}

		if len(turn.Chunks) > 0 {
			m.emitChunks(ctx, turn.Chunks, stream, yield)
			return
		}

		if turn.Response == nil {
			yield(nil, fmt.Errorf("mockllm: scripted turn has neither Response, Chunks, nor Err"))
			return
		}

		resp := m.prepareResponse(turn.Response)
		yield(resp, nil)
	}
}

func (m *Model) emitChunks(ctx context.Context, chunks []string, stream bool, yield func(*model.LLMResponse, error) bool) {
	var fullText string
	for _, chunk := range chunks {
		if err := ctx.Err(); err != nil {
			yield(nil, err)
			return
		}
		fullText += chunk
		if stream {
			partial := &model.LLMResponse{
				Content:      genai.NewContentFromText(chunk, genai.RoleModel),
				Partial:      true,
				TurnComplete: false,
			}
			if !yield(partial, nil) {
				return
			}
		}
	}

	final := &model.LLMResponse{
		Content:      genai.NewContentFromText(fullText, genai.RoleModel),
		Partial:      false,
		TurnComplete: true,
		FinishReason: genai.FinishReasonStop,
	}
	yield(final, nil)
}

func (m *Model) prepareResponse(src *model.LLMResponse) *model.LLMResponse {
	resp := *src
	if src.Content != nil {
		contentCopy := *src.Content
		contentCopy.Parts = make([]*genai.Part, len(src.Content.Parts))
		for i, p := range src.Content.Parts {
			if p == nil {
				continue
			}
			pCopy := *p
			if p.FunctionCall != nil {
				fcCopy := *p.FunctionCall
				if fcCopy.ID == "" {
					fcCopy.ID = m.nextCallID()
				}
				if p.FunctionCall.Args != nil {
					fcCopy.Args = maps.Clone(p.FunctionCall.Args)
				}
				pCopy.FunctionCall = &fcCopy
			}
			contentCopy.Parts[i] = &pCopy
		}
		resp.Content = &contentCopy
	}
	if resp.FinishReason == "" && resp.ErrorCode == "" {
		resp.FinishReason = genai.FinishReasonStop
	}
	if !resp.Partial {
		resp.TurnComplete = true
	}
	return &resp
}

func (m *Model) nextCallID() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.callSeq++
	return fmt.Sprintf("call_%d", m.callSeq)
}

// Requests returns a snapshot slice of all LLMRequests received so far.
func (m *Model) Requests() []*model.LLMRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.requests)
}

// LastRequest returns the most recent LLMRequest received, or nil if none.
func (m *Model) LastRequest() *model.LLMRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.requests) == 0 {
		return nil
	}
	return m.requests[len(m.requests)-1]
}

// CallCount returns the number of GenerateContent invocations recorded.
func (m *Model) CallCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.requests)
}

// Reset clears recorded requests and resets the script cursor to zero.
func (m *Model) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cursor = 0
	m.callSeq = 0
	m.requests = nil
}

func cloneRequest(req *model.LLMRequest) *model.LLMRequest {
	if req == nil {
		return nil
	}
	out := &model.LLMRequest{
		Model:    req.Model,
		Contents: slices.Clone(req.Contents),
		Config:   req.Config,
	}
	if req.Tools != nil {
		out.Tools = maps.Clone(req.Tools)
	}
	return out
}
