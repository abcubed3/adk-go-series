// Package main implements Part 6 of the "Google ADK in Go (v2.8.0)" series:
// lifecycle callbacks, cross-cutting plugins (guardrail, loggingplugin,
// retryandreflect, functioncallmodifier), and both HITL mechanisms
// (toolconfirmation and durable workflow pause/resume).
package main

import (
	"context"
	"log"
	"os"
	"os/signal"
	"sync/atomic"
	"syscall"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/tool"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	m, err := gemini.NewModel(ctx, "gemini-2.5-flash", &genai.ClientConfig{
		APIKey: os.Getenv("GOOGLE_API_KEY"),
	})
	if err != nil {
		log.Fatalf("create gemini model: %v", err)
	}

	scaleTool, err := NewScaleClusterTool(nil)
	if err != nil {
		log.Fatalf("create scale tool: %v", err)
	}
	breakglassTool, err := NewBreakglassTool()
	if err != nil {
		log.Fatalf("create breakglass tool: %v", err)
	}
	queryTool, err := NewMaintenanceQueryTool(nil)
	if err != nil {
		log.Fatalf("create query tool: %v", err)
	}
	var quotaAttempts atomic.Int32
	quotaTool, err := NewFlakyQuotaTool(&quotaAttempts)
	if err != nil {
		log.Fatalf("create quota tool: %v", err)
	}

	opsAgent, err := NewOperationsAgent(m, []tool.Tool{scaleTool, breakglassTool, queryTool, quotaTool})
	if err != nil {
		log.Fatalf("create operations agent: %v", err)
	}

	guardrailPlugin, _, err := NewGuardrailPlugin(GuardrailConfig{
		MaxModelCallsPerInvocation: 8,
		BlockedArgSubstrings:       []string{"DROP TABLE", "--force-prod-wipe"},
	})
	if err != nil {
		log.Fatalf("create guardrail plugin: %v", err)
	}

	builtins, err := NewBuiltInPlugins()
	if err != nil {
		log.Fatalf("create builtin plugins: %v", err)
	}
	plugins := append([]*plugin.Plugin{guardrailPlugin}, builtins...)

	l := full.NewLauncher()
	if err := l.Execute(ctx, &launcher.Config{
		AgentLoader: agent.NewSingleLoader(opsAgent),
		PluginConfig: runner.PluginConfig{
			Plugins: plugins,
		},
	}, os.Args[1:]); err != nil {
		log.Fatalf("run launcher: %v\n\n%s", err, l.CommandLineSyntax())
	}
}
