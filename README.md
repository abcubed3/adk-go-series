# Google ADK in Go (v2.8.0) — 8-Part Companion Examples

This Go module (`github.com/abcubed3/adk-go-series`) contains the compile-verified, race-tested companion code for Abdul Salam's 8-part engineering series on **Google's Agent Development Kit (ADK) in Go (`google.golang.org/adk/v2 v2.8.0`)** on [abcubed3.dev](https://abcubed3.dev/writing).

Every package is structured so you can:

1. Run **hermetic, zero-network unit and integration tests** offline using `internal/mockllm` (implementing `model.LLM`) with `go test -race ./...`.
2. Run **live Gemini agents** locally via `GOOGLE_API_KEY` and ADK's `cmd/launcher/full` (`console` or `web api webui`).

---

## Prerequisites

- **Go**: `1.26.10` or newer (`go.mod` targets `go 1.26.10`)
- **ADK Go**: `google.golang.org/adk/v2 v2.8.0` (with `google.golang.org/genai v1.79.1`, `github.com/modelcontextprotocol/go-sdk v1.8.0`, `github.com/a2aproject/a2a-go/v2 v2.7.0`, `go.opentelemetry.io/otel v1.47.0`)
- **Optional (Live Gemini runs only)**:
  - `GOOGLE_API_KEY` — Gemini API key from Google AI Studio (or Vertex AI credentials)
  - `GEMINI_MODEL` — optional model override (defaults to `gemini-2.5-flash` where supported)

---

## Quickstart: Zero-Key Offline Verification

Clone the repository and run all unit, workflow, MCP in-memory, A2A loopback, HITL pause/resume, evaluation, and Cloud Run server tests offline without an API key:

```bash
git clone https://github.com/abcubed3/adk-go-series.git
cd adk-go-series
go build ./...
go vet ./...
go test -v -race ./...
```

---

## Running Individual Examples

### Offline Mock-Driven Demos (No `GOOGLE_API_KEY` Required)

```bash
# Part 3: Scoped state (app:, user:, temp:), memory, artifacts, compaction
go run ./part03-state-memory

# Part 4: Classic composites, v2 DAG graph (JoinNode + Route), DynamicNode, ModeTask
go run ./part04-workflows

# Part 7: Streaming SSE capture + trajectory & exp/classifier evaluation harness
go run ./part07-testing-eval --mock

# Part 8: Cloud Run HTTP/A2A server + GenAI OTel + SQLite sessions (mock model fallback)
go run ./part08-production-cloudrun
```

### Live Gemini Runs (Requires `GOOGLE_API_KEY`)

```bash
export GOOGLE_API_KEY="your-gemini-api-key"

# Part 1: Direct single-turn run or interactive console / Web UI launcher
go run ./part01-first-agent
go run ./part01-first-agent console
go run ./part01-first-agent web api webui

# Part 2: Type-safe tools, recoverable errors, OutputSchema + OutputKey
go run ./part02-tools
go run ./part02-tools console

# Part 5: Filtered MCP toolset + loopback A2A v2 specialist via launcher
go run ./part05-mcp-a2a console

# Part 6: Guardrail plugin stack + toolconfirmation HITL via launcher
go run ./part06-guardrails-hitl console

# Part 7: Live Gemini evaluation run (omit --mock when GOOGLE_API_KEY is set)
go run ./part07-testing-eval

# Part 8: Live Gemini Cloud Run server (HTTP /v1/invoke, A2A, /healthz, /readyz)
go run ./part08-production-cloudrun
```

---

## Repository Layout & Article Index

| Part | Go Package | Key ADK Go v2.8.0 Primitives | Article |
| :--- | :--- | :--- | :--- |
| **Shared** | [`internal/mockllm`](./internal/mockllm) | Thread-safe `model.LLM` fake (`TextTurn`, `StreamTextTurn`, `ToolCallTurn`, request capture) | Used across Parts 1–8 |
| **Part 1** | [`part01-first-agent`](./part01-first-agent) | `llmagent.New`, `runner.New`, `session.InMemoryService`, `iter.Seq2`, `full.NewLauncher`, `StrictContextMock` | [First Agent & Core Architecture](https://abcubed3.dev/writing/google-adk-go-part-1-first-agent-and-core-architecture) |
| **Part 2** | [`part02-tools`](./part02-tools) | `functiontool.New`, `jsonschema.For`, unified `agent.Context`, `geminitool.GoogleSearch`, `OutputSchema` + `OutputKey` | [Tools, Function Calling & Structured Output](https://abcubed3.dev/writing/google-adk-go-part-2-tools-function-calling-and-structured-output) |
| **Part 3** | [`part03-state-memory`](./part03-state-memory) | `session.Service`, `app:`/`user:`/`temp:` prefixes, `instructionutil.InjectSessionState`, `compaction`, `memory.Service`, `artifact.Service` | [Sessions, State, Memory & Artifacts](https://abcubed3.dev/writing/google-adk-go-part-3-sessions-state-memory-and-artifacts) |
| **Part 4** | [`part04-workflows`](./part04-workflows) | `sequentialagent`, `parallelagent`, `loopagent`, `workflow` + `workflowagent`, `JoinNode`, `DynamicNode`, `ModeTask`, `agenttool` | [Multi-Agent Workflows & Graph Orchestration](https://abcubed3.dev/writing/google-adk-go-part-4-multi-agent-workflows-and-graph-orchestration) |
| **Part 5** | [`part05-mcp-a2a`](./part05-mcp-a2a) | `tool/mcptoolset`, `tool.FilterToolset`, `mcp.NewInMemoryTransports`, `server/adka2a/v2`, `agent/remoteagent/v2` | [MCP Tools & A2A Interoperability](https://abcubed3.dev/writing/google-adk-go-part-5-mcp-tools-and-a2a-interoperability) |
| **Part 6** | [`part06-guardrails-hitl`](./part06-guardrails-hitl) | Lifecycle callbacks, `plugin.New`, `loggingplugin`, `retryandreflect`, `functioncallmodifier`, `toolconfirmation`, `adk_request_input` | [Callbacks, Plugins, Guardrails & HITL](https://abcubed3.dev/writing/google-adk-go-part-6-callbacks-plugins-guardrails-and-hitl) |
| **Part 7** | [`part07-testing-eval`](./part07-testing-eval) | `StreamingModeSSE`, `functiontool.NewStreaming`, `StrictContextMock`, trajectory gates, `exp/classifier` judge rubrics | [Streaming, Evaluation & Testing](https://abcubed3.dev/writing/google-adk-go-part-7-streaming-evaluation-and-testing) |
| **Part 8** | [`part08-production-cloudrun`](./part08-production-cloudrun) | `telemetry.New` (GenAI semconv v1.44.0), `log/slog`, `session/database`, `session/vertexai`, `artifact/gcsartifact`, `Dockerfile` | [Production Observability & Cloud Run](https://abcubed3.dev/writing/google-adk-go-part-8-production-observability-and-cloud-run) |
