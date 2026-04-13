# Inspect AI Architecture Reference

## Module Overview

```
inspect_ai          — Tasks, evaluation, scoring
inspect_ai.solver   — Prompting and elicitation
inspect_ai.tool     — Built-in and custom tool functions
inspect_ai.agent    — Agent scaffolds and protocols
inspect_ai.scorer   — Task scoring and metrics
inspect_ai.model    — Model interface and providers
inspect_ai.dataset  — Reading samples from datasets
inspect_ai.approval — Approvers and approval policies
inspect_ai.log      — List, read, write, and analyse logs
inspect_ai.analysis — Data frames for analysis
inspect_ai.util     — Miscellaneous utility functions
```

## Datasets

### Sample Class
```python
Sample(
    input="prompt text" | [ChatMessage(...)],  # Required
    target="expected output" | ["a", "b"],     # Optional
    choices=["A", "B", "C", "D"],              # For multiple choice
    id="unique-id",                            # Auto-increments if omitted
    metadata={"key": "value"},                 # Arbitrary data
    sandbox="docker" | ("docker", "compose.yaml"),
    files={"/sandbox/path": "local/path"},     # Files to copy into sandbox
    setup="setup_script.sh",                   # Setup script (5-min timeout)
)
```

### Loading Functions
```python
csv_dataset("data.csv")
json_dataset("data.json")    # or .jsonl
hf_dataset("openai_humaneval", split="test", sample_fields=FieldSpec(...), trust=True)
MemoryDataset([Sample(...), Sample(...)])

# Field mapping
FieldSpec(input="question", target="answer", id="qid", metadata=["category"])

# Custom mapping
def record_to_sample(record):
    return Sample(input=record["q"], target=record["a"])
json_dataset("data.jsonl", record_to_sample)
```

### Typed Metadata
```python
from pydantic import BaseModel

class MyMetadata(BaseModel, frozen=True):
    category: str
    difficulty: float

dataset = json_dataset("data.jsonl", FieldSpec(metadata=MyMetadata))
# In solver/scorer: metadata = state.metadata_as(MyMetadata)
```

### Filtering and Shuffling
```python
dataset = dataset.filter(lambda s: s.metadata["category"] == "hard")
dataset = dataset[0:100]
dataset = dataset.shuffle(seed=42)
dataset = dataset.shuffle_choices(seed=42)  # Randomize MC options
```

## Solvers

### TaskState
```python
class TaskState:
    messages: list[ChatMessage]       # Conversation history
    user_prompt: ChatMessageUser      # First user message (convenience)
    output: ModelOutput               # Last model output
    input: str | list[ChatMessage]    # Original sample input (immutable)
    input_text: str                   # Input as string
    sample_id: int | str
    epoch: int
    metadata: dict                    # Read-only sample metadata
    choices: list[str] | None
    model: ModelName
    tools: list[Tool]
    tool_choice: ToolChoice
    target: Target
    scores: dict[str, Score]          # Solver-generated scores
    completed: bool                   # Set True for early termination
```

### Built-in Solvers
| Solver | Purpose |
|--------|---------|
| `generate()` | Call model, collect output (default if none specified) |
| `system_message(msg)` | Prepend system message |
| `user_message(msg)` | Append user message |
| `prompt_template(tmpl)` | Format input with `{prompt}` placeholder + metadata vars |
| `chain_of_thought()` | Standard CoT template |
| `self_critique(model=...)` | Critique + regenerate |
| `multiple_choice(cot=False)` | A/B/C/D choices (includes its own generate) |
| `use_tools(tools)` | Make tools available for generate() |
| `chain(solvers)` | Compose solvers into reusable unit |
| `fork(solvers)` | Parallel execution branches |

### Custom Solver Pattern
```python
@solver
def my_solver(template: str = "default.txt"):
    prompt = resource(template)
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.user_prompt.text = prompt.format(prompt=state.user_prompt.text)
        return await generate(state)
    return solve
```

### Using Models Within Solvers
```python
model = get_model()                              # Current eval model
model = get_model("openai/gpt-4o")               # Specific model
model = get_model(role="grader")                  # Role-based (call inside solve())
response = await model.generate("prompt text")
response = await model.generate(state.messages, tools=tools)
```

## Scorers

### Built-in Scorers
| Scorer | Description |
|--------|-------------|
| `exact()` | Normalized string equality |
| `match(location="end")` | Flexible match (beginning/end/any) |
| `includes(ignore_case=True)` | Substring check |
| `pattern(regex)` | Regex extraction |
| `answer()` | "ANSWER:" prefix extraction |
| `choice()` | For `multiple_choice()` solver |
| `f1()` | F1 score |
| `math()` | SymPy-based math equivalence |
| `model_graded_qa(model=...)` | LLM judges answer quality |
| `model_graded_fact(model=...)` | LLM checks factual accuracy |

### Multiple Scorers
```python
Task(scorer=[
    model_graded_qa(model="openai/gpt-4o"),
    model_graded_qa(model="google/gemini-2.5-pro"),
])
```

### Dict-Valued Scores (Multiple Metrics)
```python
@scorer(metrics={"precision": [mean()], "recall": [mean()], "*": [stderr()]})
def multi_metric():
    async def score(state, target):
        return Score(value={"precision": 0.9, "recall": 0.8})
    return score
```

### Built-in Metrics
`accuracy()`, `mean()`, `var()`, `std()`, `stderr()`, `bootstrap_stderr()`

### Grouped Metrics
```python
metrics=[grouped(accuracy(), "category"), stderr()]
```

### Epochs and Reducers
```python
Task(epochs=Epochs(5, "mode"))          # 5 epochs, mode reducer
Task(epochs=Epochs(10, ["mean", "at_least_3"]))  # Multiple reducers
```
Reducers: `mean`, `median`, `mode`, `max`, `pass_at_{k}`, `at_least_{k}`

## Agents

### ReAct Agent (Built-in)
```python
react(
    prompt="System instructions",
    tools=[bash(), python(), text_editor()],
    attempts=3,                              # Retry on wrong answer
    submit=True,                             # Use submit() tool
    on_continue="Keep trying.",              # When model stops calling tools
    compaction=CompactionEdit(threshold=0.9), # Context management
    model=get_model("anthropic/claude-sonnet-4-0"),
)
```

### Custom Agent
```python
@agent
def my_agent(model: str | None = None) -> Agent:
    async def execute(state: AgentState) -> AgentState:
        state.messages.append(ChatMessageSystem(content="Instructions"))
        messages, output = await get_model(model).generate_loop(
            state.messages, tools=[web_search(), bash()]
        )
        state.output = output
        state.messages.extend(messages)
        return state
    return execute
```

### Agent Usage Patterns
```python
# As solver
eval("task.py", solver=my_agent())

# Direct execution
state = await run(my_agent(), "What is 2+2?")

# As tool (string in/out)
use_tools(as_tool(my_agent()))

# As handoff (forwards conversation)
use_tools(handoff(my_agent()))
```

### Agent Limits
```python
from inspect_ai.agent import token_limit, message_limit, time_limit, working_limit, cost_limit

as_solver(my_agent(), limits=[token_limit(500_000), time_limit(300)])
```

### Compaction Strategies
| Strategy | Description |
|----------|-------------|
| `CompactionAuto` | Tries native first, falls back to summary |
| `CompactionNative` | Provider API (OpenAI/Anthropic only) |
| `CompactionSummary` | Model summarizes history |
| `CompactionEdit` | Remove tool outputs, keep recent thinking |
| `CompactionTrim` | Trim to preserve percentage |

### Sample Store (Stateful Agents)
```python
from inspect_ai.util import StoreModel, store_as
from pydantic import Field

class AgentData(StoreModel):
    active: bool = Field(default=False)
    tries: int = Field(default=0)
    actions: list[str] = Field(default_factory=list)

# In solver/tool:
data = store_as(AgentData)
data.active = True
```

## Tools

### Built-in Tools
| Tool | Description |
|------|-------------|
| `bash(timeout=180)` | Shell commands (requires sandbox) |
| `python(timeout=180)` | Python execution (requires sandbox) |
| `bash_session()` | Stateful shell |
| `text_editor()` | View/create/edit files |
| `web_browser()` | Headless Chromium |
| `web_search()` | Web search with summaries |
| `computer()` | Desktop interaction (screenshots, mouse, keyboard) |
| `think()` | Extra thinking step |
| `memory()` | Store/retrieve info via files |
| `skill()` | Specialized task knowledge |

### Custom Tool
```python
@tool
def fetch_data():
    async def execute(url: str, format: str = "json") -> str:
        """Fetch data from a URL.
        Args:
            url: The URL to fetch.
            format: Response format (json or text).
        Returns:
            The fetched data.
        """
        # Implementation
        return result
    return execute
```

### Tool Customization
```python
from inspect_ai.tool import tool_with, ToolDef

# Rename/redescribe existing tool
my_bash = tool_with(bash(), name="shell", description="Run shell commands")

# Dynamic tool from function
tool_def = ToolDef(tool=my_func, name="calc", description="Calculator")
```

### MCP Servers
```python
from inspect_ai.tool import mcp_server_stdio, mcp_server_http, mcp_server_sandbox

git = mcp_server_stdio(name="Git", command="python3", args=["-m", "mcp_server_git"])
api = mcp_server_http(name="API", url="https://api.example.com/mcp")
```

## Sandboxing

### Supported Types
Docker (built-in), Kubernetes (`inspect-k8s-sandbox`), Modal, Daytona, EC2, Proxmox, Local

### Docker Setup
```yaml
# compose.yaml
services:
  default:
    build: .
    init: true
    command: tail -f /dev/null
    cpus: 1.0
    mem_limit: 0.5gb
    network_mode: none
```

### Multiple Environments
```yaml
services:
  default:
    image: agent-env
  victim:
    image: victim-env
```
Access: `sandbox()` (default), `sandbox("victim")` (named)

### Sandbox API
```python
from inspect_ai.util import sandbox

result = await sandbox().exec(["ls", "-la"], timeout=30)
content = await sandbox().read_file("/path/to/file")
await sandbox().write_file("/path/to/file", "content")
```

## Extensions

Five extension points via setuptools entry points (`[project.entry-points.inspect_ai]`):
1. **Model APIs** -- `@modelapi` decorator
2. **Sandbox Environments** -- `@sandboxenv` decorator
3. **Approvers** -- `@approver` decorator
4. **Storage** -- fsspec filesystems
5. **Hooks** -- `@hooks` decorator (`on_run_start`, `on_run_end`, `on_sample_end`, `override_api_key`)

## Approval Policies

```yaml
# approval.yaml
approvers:
  - name: human
    tools: ["bash", "python"]
  - name: auto
    tools: "*"
```

```python
from inspect_ai.approval import ApprovalPolicy, human_approver, auto_approver
approval = [
    ApprovalPolicy(human_approver(), ["bash", "python"]),
    ApprovalPolicy(auto_approver(), "*"),
]
```

## Eval Logs

```python
from inspect_ai.log import (
    list_eval_logs, read_eval_log, read_eval_log_samples,
    write_eval_log, edit_score, ScoreEdit, ProvenanceData
)

logs = list_eval_logs("./logs")
log = read_eval_log("./logs/file.eval")
log_header = read_eval_log("./logs/file.eval", header_only=True)

# Score editing
edit = ScoreEdit(value=0.95, explanation="Corrected",
                 provenance=ProvenanceData(author="alice", reason="fix"))
edit_score(log=log, sample_id="42", score_name="accuracy", edit=edit)
```

## Model Providers (30+)

| Provider | Model String | Env Var |
|----------|-------------|---------|
| OpenAI | `openai/gpt-4o` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/claude-sonnet-4-0` | `ANTHROPIC_API_KEY` |
| Google | `google/gemini-2.5-pro` | `GOOGLE_API_KEY` |
| Grok | `grok/grok-3` | `GROK_API_KEY` |
| Mistral | `mistral/mistral-large-latest` | `MISTRAL_API_KEY` |
| HuggingFace | `hf/meta-llama/Llama-2-7b` | `HF_TOKEN` |
| vLLM | `vllm/model-name` | — |
| Ollama | `ollama/llama3` | — |
| Together | `together/meta-llama/...` | `TOGETHER_API_KEY` |
| Bedrock | `bedrock/anthropic.claude-3-5-sonnet` | AWS credentials |

### Model Roles
```python
Task(model_roles={"grader": "openai/gpt-4o", "red_team": "anthropic/claude-sonnet-4-0"})
# In solver/scorer: model = get_model(role="grader")
```

## CLI Reference

```bash
# Basic eval
inspect eval task.py --model openai/gpt-4o

# With options
inspect eval task.py --limit 50 --temperature 0.7 --max-tokens 4096
inspect eval task.py -T param=value  # Task args
inspect eval task.py -M provider_arg=value  # Model args
inspect eval task.py --epochs 5 --epochs-reducer mode

# Eval sets
inspect eval-set dir/ --model m1,m2 --log-dir logs-run

# Logs
inspect view
inspect log list --json
inspect eval-retry logs/failed.eval

# Scoring
inspect eval task.py --no-score
inspect score logs/file.eval --scorer match

# Sandbox
inspect sandbox cleanup docker

# Tracing
inspect trace anomalies
inspect trace http --failed

# Cache
inspect cache list
inspect cache clear
```
