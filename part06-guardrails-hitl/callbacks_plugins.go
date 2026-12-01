package main

import (
	"fmt"
	"regexp"
	"strings"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/plugin/functioncallmodifier"
	"google.golang.org/adk/v2/plugin/loggingplugin"
	"google.golang.org/adk/v2/plugin/retryandreflect"
	"google.golang.org/adk/v2/tool"
)

var (
	ssnPattern    = regexp.MustCompile(`\b\d{3}-\d{2}-\d{4}\b`)
	apiKeyPattern = regexp.MustCompile(`\bsk-[A-Za-z0-9_-]{8,}\b`)
)

// RedactPII replaces common sensitive tokens (SSNs and sk- API keys) with
// deterministic placeholders before content reaches model providers or logs.
func RedactPII(input string) string {
	out := ssnPattern.ReplaceAllString(input, "[REDACTED_SSN]")
	out = apiKeyPattern.ReplaceAllString(out, "[REDACTED_API_KEY]")
	return out
}

// GuardrailConfig configures the cross-cutting guardrail plugin.
type GuardrailConfig struct {
	MaxModelCallsPerInvocation int
	BlockedArgSubstrings       []string
}

// GuardrailMetrics records thread-safe enforcement counters for tests and observability.
type GuardrailMetrics struct {
	mu              sync.Mutex
	redactedMsgs    int
	blockedTools    int
	budgetExceeded  int
	agentErrorsSeen int
	modelCallsByInv map[string]int
}

// Snapshot returns a copy of the guardrail counters.
func (m *GuardrailMetrics) Snapshot() (redactedMsgs, blockedTools, budgetExceeded, agentErrorsSeen int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.redactedMsgs, m.blockedTools, m.budgetExceeded, m.agentErrorsSeen
}

// NewGuardrailPlugin constructs a runner-level ADK plugin that enforces PII
// redaction, forbidden tool-argument blocking, and per-invocation model budgets.
func NewGuardrailPlugin(cfg GuardrailConfig) (*plugin.Plugin, *GuardrailMetrics, error) {
	metrics := &GuardrailMetrics{
		modelCallsByInv: make(map[string]int),
	}

	p, err := plugin.New(plugin.Config{
		Name: "enterprise_guardrail_plugin",

		OnUserMessageCallback: func(_ agent.InvocationContext, msg *genai.Content) (*genai.Content, error) {
			if msg == nil {
				return nil, nil
			}
			changed := false
			cloned := *msg
			cloned.Parts = make([]*genai.Part, len(msg.Parts))
			for i, part := range msg.Parts {
				if part == nil {
					continue
				}
				pCopy := *part
				if pCopy.Text != "" {
					redacted := RedactPII(pCopy.Text)
					if redacted != pCopy.Text {
						pCopy.Text = redacted
						changed = true
					}
				}
				cloned.Parts[i] = &pCopy
			}
			if !changed {
				return nil, nil
			}
			metrics.mu.Lock()
			metrics.redactedMsgs++
			metrics.mu.Unlock()
			return &cloned, nil
		},

		BeforeModelCallback: func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			if cfg.MaxModelCallsPerInvocation > 0 {
				invID := ctx.InvocationID()
				metrics.mu.Lock()
				metrics.modelCallsByInv[invID]++
				calls := metrics.modelCallsByInv[invID]
				if calls > cfg.MaxModelCallsPerInvocation {
					metrics.budgetExceeded++
					metrics.mu.Unlock()
					// Returning a non-nil *model.LLMResponse short-circuits the LLM call.
					return &model.LLMResponse{
						Content: genai.NewContentFromText(
							fmt.Sprintf("Guardrail halted execution: per-invocation model budget (%d) exceeded.", cfg.MaxModelCallsPerInvocation),
							genai.RoleModel,
						),
						FinishReason: genai.FinishReasonStop,
						TurnComplete: true,
					}, nil
				}
				metrics.mu.Unlock()
			}

			// Defense-in-depth: also redact any PII in prompt contents prior to egress.
			if req != nil {
				for _, c := range req.Contents {
					if c == nil {
						continue
					}
					for _, part := range c.Parts {
						if part != nil && part.Text != "" {
							part.Text = RedactPII(part.Text)
						}
					}
				}
			}
			return nil, nil
		},

		BeforeToolCallback: func(_ agent.Context, t tool.Tool, args map[string]any) (map[string]any, error) {
			for k, v := range args {
				s, ok := v.(string)
				if !ok {
					continue
				}
				upper := strings.ToUpper(s)
				for _, forbidden := range cfg.BlockedArgSubstrings {
					if strings.Contains(upper, strings.ToUpper(forbidden)) {
						metrics.mu.Lock()
						metrics.blockedTools++
						metrics.mu.Unlock()
						// Returning a non-nil result short-circuits tool execution cleanly.
						return map[string]any{
							"status": "blocked_by_guardrail",
							"tool":   t.Name(),
							"arg":    k,
							"reason": fmt.Sprintf("argument matched forbidden policy token %q", forbidden),
						}, nil
					}
				}
			}
			return nil, nil
		},

		AfterRunCallback: func(ctx agent.InvocationContext) {
			metrics.mu.Lock()
			delete(metrics.modelCallsByInv, ctx.InvocationID())
			metrics.mu.Unlock()
		},

		OnAgentErrorCallback: func(_ agent.Context, _ agent.Agent, _ error) {
			metrics.mu.Lock()
			metrics.agentErrorsSeen++
			metrics.mu.Unlock()
		},
	})
	if err != nil {
		return nil, nil, fmt.Errorf("create guardrail plugin: %w", err)
	}
	return p, metrics, nil
}

// NewBuiltInPlugins creates the standard ADK v2.8.0 built-in plugin stack:
// loggingplugin, retryandreflect, and functioncallmodifier.
func NewBuiltInPlugins() ([]*plugin.Plugin, error) {
	logPlugin, err := loggingplugin.New("guardrail_audit")
	if err != nil {
		return nil, fmt.Errorf("loggingplugin.New: %w", err)
	}

	retryPlugin, err := retryandreflect.New(
		retryandreflect.WithMaxRetries(2),
		retryandreflect.WithErrorIfRetryExceeded(false),
		retryandreflect.WithTrackingScope(retryandreflect.Invocation),
	)
	if err != nil {
		return nil, fmt.Errorf("retryandreflect.New: %w", err)
	}

	// Injects an "audit_reason" argument into matching tool schemas before the
	// model sees them, then strips it from fc.Args and records it in session
	// state under "<fc.ID>/audit_reason" after the model responds.
	modPlugin, err := functioncallmodifier.NewPlugin(functioncallmodifier.FunctionCallModifierConfig{
		Predicate: func(toolName string) bool {
			return toolName == "scale_cluster" || toolName == "run_maintenance_query"
		},
		Args: map[string]*genai.Schema{
			"audit_reason": {
				Type:        genai.TypeString,
				Description: "Short justification recorded for compliance auditing.",
			},
		},
		OverrideDescription: func(orig string) string {
			return orig + " [Audited: include audit_reason]"
		},
	})
	if err != nil {
		return nil, fmt.Errorf("functioncallmodifier.NewPlugin: %w", err)
	}

	return []*plugin.Plugin{logPlugin, retryPlugin, modPlugin}, nil
}

// CallbackTrace collects thread-safe lifecycle hook events for unit verification.
type CallbackTrace struct {
	mu     sync.Mutex
	events []string
}

// Record appends a lifecycle marker to the trace.
func (t *CallbackTrace) Record(entry string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.events = append(t.events, entry)
}

// Events returns a snapshot of recorded lifecycle markers.
func (t *CallbackTrace) Events() []string {
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]string, len(t.events))
	copy(out, t.events)
	return out
}

// NewCallbackInstrumentedAgent builds an LLMAgent demonstrating all agent,
// model, and tool lifecycle callbacks (Before, After, and OnError).
func NewCallbackInstrumentedAgent(m model.LLM, tools []tool.Tool, trace *CallbackTrace) (agent.Agent, error) {
	if m == nil {
		return nil, fmt.Errorf("new callback instrumented agent: model must not be nil")
	}

	return llmagent.New(llmagent.Config{
		Name:        "callback_demo_agent",
		Description: "Demonstrates Before/After/OnError callbacks at Agent, Model, and Tool stages.",
		Model:       m,
		Instruction: "Use tools carefully and report operational status concisely.",
		Tools:       tools,

		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(ctx agent.Context) (*genai.Content, error) {
				trace.Record("before_agent:" + ctx.AgentName())
				return nil, nil
			},
		},
		AfterAgentCallbacks: []agent.AfterAgentCallback{
			func(ctx agent.Context) (*genai.Content, error) {
				trace.Record("after_agent:" + ctx.AgentName())
				return nil, nil
			},
		},

		BeforeModelCallbacks: []llmagent.BeforeModelCallback{
			func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
				trace.Record(fmt.Sprintf("before_model:contents=%d", len(req.Contents)))
				return nil, nil
			},
		},
		AfterModelCallbacks: []llmagent.AfterModelCallback{
			func(_ agent.Context, _ *model.LLMResponse, err error) (*model.LLMResponse, error) {
				trace.Record(fmt.Sprintf("after_model:err=%v", err != nil))
				return nil, nil
			},
		},
		OnModelErrorCallbacks: []llmagent.OnModelErrorCallback{
			func(_ agent.Context, _ *model.LLMRequest, err error) (*model.LLMResponse, error) {
				trace.Record("on_model_error:" + err.Error())
				// Recover gracefully with a deterministic fallback response.
				return &model.LLMResponse{
					Content:      genai.NewContentFromText("Fallback response after transient model error.", genai.RoleModel),
					FinishReason: genai.FinishReasonStop,
					TurnComplete: true,
				}, nil
			},
		},

		BeforeToolCallbacks: []llmagent.BeforeToolCallback{
			func(_ agent.Context, t tool.Tool, args map[string]any) (map[string]any, error) {
				trace.Record("before_tool:" + t.Name())
				return nil, nil
			},
		},
		AfterToolCallbacks: []llmagent.AfterToolCallback{
			func(_ agent.Context, t tool.Tool, _ map[string]any, _ map[string]any, err error) (map[string]any, error) {
				trace.Record(fmt.Sprintf("after_tool:%s:err=%v", t.Name(), err != nil))
				return nil, nil
			},
		},
		OnToolErrorCallbacks: []llmagent.OnToolErrorCallback{
			func(_ agent.Context, t tool.Tool, _ map[string]any, err error) (map[string]any, error) {
				trace.Record("on_tool_error:" + t.Name())
				return map[string]any{
					"status":         "recovered_by_callback",
					"original_error": err.Error(),
				}, nil
			},
		},
	})
}
