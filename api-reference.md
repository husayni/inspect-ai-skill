# Inspect AI API Reference

Complete API signatures for all major functions and classes.

## Core: `inspect_ai`

### eval()
```python
eval(
    tasks: str | list[str] | Task | list[Task],
    model: str | Model | list[str | Model] | None = None,
    model_base_url: str | None = None,
    model_args: dict[str, Any] = {},
    task_args: dict[str, Any] = {},
    solver: Solver | list[Solver] | None = None,
    solver_args: dict[str, Any] = {},
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    sandbox: str | tuple[str, str] | SandboxEnvironmentSpec | None = None,
    approval: str | list[ApprovalPolicy] | None = None,
    log_dir: str | None = None,
    log_format: str = "eval",
    limit: int | tuple[int, int] | None = None,
    sample_id: str | int | list[str | int] | None = None,
    epochs: int | Epochs | None = None,
    fail_on_error: bool | float | None = None,
    retry_on_error: int | None = None,
    message_limit: int | None = None,
    token_limit: int | None = None,
    time_limit: int | None = None,
    working_limit: int | None = None,
    max_samples: int | None = None,
    max_tasks: int | None = None,
    max_subprocesses: int | None = None,
    max_sandboxes: int | None = None,
    log_samples: bool | None = None,
    log_images: bool | None = None,
    log_buffer: int | None = None,
    score: bool = True,
    debug_errors: bool | None = None,
    max_connections: int | None = None,
    max_retries: int | None = None,
    timeout: int | None = None,
    cache: bool | CachePolicy | None = None,
    **kwargs: Unpack[GenerateConfigArgs],
) -> list[EvalLog]
```

### eval_set()
```python
eval_set(
    tasks: str | list[str] | Task | list[Task] | TaskInfo | list[TaskInfo],
    log_dir: str,  # REQUIRED
    model: str | Model | list[str | Model] | None = None,
    retry_attempts: int = 10,
    retry_wait: int = 30,
    retry_connections: float = 0.5,
    retry_cleanup: bool = True,
    max_tasks: int | None = None,  # Default: max(4, num_models)
    **kwargs,  # Same as eval()
) -> tuple[bool, list[EvalLog]]
```

### Task
```python
Task(
    dataset: Dataset | Sequence[Sample],
    solver: Solver | list[Solver] = [generate()],
    scorer: Scorer | list[Scorer] | dict[str, Scorer] | None = None,
    metrics: list[Metric] | dict[str, list[Metric]] | None = None,
    config: GenerateConfig | None = None,
    sandbox: str | tuple[str, str] | SandboxEnvironmentSpec | None = None,
    approval: str | list[ApprovalPolicy] | None = None,
    epochs: int | Epochs | None = None,
    fail_on_error: bool | float | None = None,
    message_limit: int | None = None,
    token_limit: int | None = None,
    time_limit: int | None = None,
    working_limit: int | None = None,
    cost_limit: float | None = None,
    model: str | Model | None = None,
    model_roles: dict[str, str | dict] | None = None,
    name: str | None = None,
    version: int = 0,
    metadata: dict[str, Any] | None = None,
    setup: Solver | list[Solver] | None = None,
    cleanup: Solver | list[Solver] | None = None,
)
```

### Epochs
```python
Epochs(
    epochs: int,
    reducer: str | list[str] | ScoreReducer | list[ScoreReducer] = "mean",
)
# Reducers: "mean", "median", "mode", "max", "pass_at_{k}", "at_least_{k}"
```

## Solvers: `inspect_ai.solver`

### Built-in Functions
```python
generate(
    config: GenerateConfig | None = None,
    cache: bool | CachePolicy | None = None,
) -> Solver

system_message(
    message: str,                    # String, file path, or URL (via resource())
    **params: dict[str, Any],        # Template variables
) -> Solver

user_message(message: str, **params) -> Solver
assistant_message(message: str, **params) -> Solver

prompt_template(
    template: str,                   # Must contain {prompt} placeholder
    **params: dict[str, Any],
) -> Solver

chain_of_thought() -> Solver

self_critique(
    critique_template: str | None = None,
    completion_template: str | None = None,
    model: str | Model | None = None,
) -> Solver

multiple_choice(
    template: str | None = None,
    cot: bool = False,
    multiple_correct: bool = False,
) -> Solver  # Includes its own generate(), do NOT add separate generate()

use_tools(
    *tools: Tool | ToolDef | ToolSource,
    tool_choice: ToolChoice = "auto",
) -> Solver

chain(*solvers: Solver) -> Solver
fork(*solvers: Solver) -> Solver
```

### @solver Decorator
```python
@solver
def my_solver(param: str = "default") -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Modify state, call await generate(state), etc.
        return state
    return solve
```

### TaskState Key Methods
```python
state.user_prompt                    # First ChatMessageUser
state.input_text                     # Input as string
state.output.completion              # Last model output text
state.metadata_as(MyModel)           # Typed metadata access
state.store_as(MyStoreModel)         # Typed store access
state.completed = True               # Early termination
```

## Scorers: `inspect_ai.scorer`

### Built-in Scorers
```python
exact() -> Scorer
match(location: str = "end", ignore_case: bool = True, numeric: bool = False) -> Scorer
includes(ignore_case: bool = True) -> Scorer
pattern(pattern: str) -> Scorer
answer(pattern: str = AnswerPattern.LINE) -> Scorer
choice() -> Scorer
f1() -> Scorer
math() -> Scorer
model_graded_qa(
    template: str | None = None,
    instructions: str | None = None,
    grade_pattern: str | None = None,
    include_history: bool | Callable = False,
    partial_credit: bool = False,
    model: list[str | Model] | str | Model | None = None,
    model_role: str | None = "grader",
) -> Scorer
model_graded_fact(model: str | Model | None = None) -> Scorer
multi_scorer(scorers: list[Scorer], reducer: str = "mode") -> Scorer
```

### Score Class
```python
Score(
    value: str | int | float | bool | dict | list,  # CORRECT, INCORRECT, or numeric
    answer: str | None = None,
    explanation: str | None = None,
    metadata: dict[str, Any] | None = None,
)
```

### @scorer Decorator
```python
@scorer(metrics=[accuracy(), stderr()])
def my_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=CORRECT, answer="extracted answer")
    return score
```

### Built-in Metrics
```python
accuracy() -> Metric     # Proportion correct
mean() -> Metric         # Mean of values
var() -> Metric          # Variance
std() -> Metric          # Standard deviation
stderr(cluster: str | None = None) -> Metric
bootstrap_stderr(num_samples: int = 1000) -> Metric
grouped(metric: Metric, field: str, all: str | None = None) -> Metric
```

### @metric Decorator
```python
@metric
def my_metric() -> Metric:
    def calculate(scores: list[SampleScore]) -> float:
        return sum(s.score.as_float() for s in scores) / len(scores)
    return calculate
```

## Agents: `inspect_ai.agent`

### react()
```python
react(
    name: str | None = None,
    description: str | None = None,
    prompt: str | AgentPrompt | None = None,
    tools: list[Tool | ToolDef | ToolSource] | None = None,
    attempts: int | AgentAttempts = 1,
    submit: bool = True,
    on_continue: None | str | Callable = None,
    retry_refusals: int | None = None,
    truncation: str | MessageFilter = "disabled",
    compaction: CompactionAuto | CompactionNative | CompactionSummary | CompactionEdit | CompactionTrim | None = None,
    model: Model | Agent | None = None,
) -> Agent
```

### AgentAttempts
```python
AgentAttempts(
    attempts: int = 1,
    incorrect_message: str = "Your answer was incorrect. Please try again.",
)
```

### @agent Decorator
```python
@agent
def my_agent(param: str = "default") -> Agent:
    async def execute(state: AgentState) -> AgentState:
        # state.messages, state.output
        return state
    return execute
```

### Agent Utilities
```python
from inspect_ai.agent import run, as_tool, as_solver, handoff

state = await run(my_agent(), "prompt")                     # Direct execution
tool = as_tool(my_agent(), name="helper")                   # String in/out tool
solver = as_solver(my_agent(), limits=[token_limit(1000)])   # As solver
handoff_tool = handoff(my_agent())                          # Forwards conversation
```

### Limits
```python
from inspect_ai.agent import token_limit, message_limit, time_limit, working_limit, cost_limit

token_limit(500_000)
message_limit(50)
time_limit(300)          # Wall-clock seconds
working_limit(120)       # Active work seconds
cost_limit(5.0)          # Dollar cost
```

## Tools: `inspect_ai.tool`

### @tool Decorator
```python
@tool(viewer=None, prompt=None, parallel=True)
def my_tool() -> Tool:
    async def execute(param: str, optional: int = 10) -> str:
        """Tool description.
        Args:
            param: Description of param.
            optional: Description of optional param.
        Returns:
            Description of return value.
        """
        return "result"
    return execute
```

### Tool Utilities
```python
tool_with(tool, name=None, description=None, parameters=None) -> Tool
ToolDef(tool=func, name="name", description="desc", parameters={}) -> ToolDef
```

### MCP Servers
```python
mcp_server_stdio(name: str, command: str, args: list[str] = []) -> ToolSource
mcp_server_http(name: str, url: str, authorization: str | None = None) -> ToolSource
mcp_server_sandbox(name: str, command: str, args: list[str] = []) -> ToolSource
```

## Models: `inspect_ai.model`

### get_model()
```python
get_model(
    model: str | Model | None = None,
    role: str | None = None,
    default: str | None = None,
    config: GenerateConfig | None = None,
    memoize: bool = True,
    **kwargs,
) -> Model
```

### Model.generate()
```python
await model.generate(
    input: str | list[ChatMessage],
    tools: list[Tool | ToolInfo] = [],
    tool_choice: ToolChoice = "auto",
    config: GenerateConfig | None = None,
    cache: bool | CachePolicy | None = None,
) -> ModelOutput
```

### Model.generate_loop()
```python
await model.generate_loop(
    messages: list[ChatMessage],
    tools: list[Tool | ToolDef | ToolSource] = [],
    **kwargs,
) -> tuple[list[ChatMessage], ModelOutput]
```

### GenerateConfig
```python
GenerateConfig(
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    stop_seqs: list[str] | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    num_choices: int | None = None,
    max_connections: int | None = None,
    max_retries: int | None = None,
    timeout: int | None = None,
    cache: bool | CachePolicy | None = None,
    reasoning_effort: str | None = None,   # none/minimal/low/medium/high
    reasoning_tokens: int | None = None,
)
```

### Message Types
```python
from inspect_ai.model import (
    ChatMessageSystem, ChatMessageUser, ChatMessageAssistant, ChatMessageTool,
    ModelOutput, ModelUsage,
)

ChatMessageSystem(content="system prompt")
ChatMessageUser(content="user message")
ChatMessageAssistant(content="response")
```

## Datasets: `inspect_ai.dataset`

```python
csv_dataset(path: str, sample_fields: FieldSpec | Callable | None = None) -> Dataset
json_dataset(path: str, sample_fields: FieldSpec | Callable | None = None) -> Dataset
hf_dataset(
    path: str,
    name: str | None = None,
    split: str = "test",
    sample_fields: FieldSpec | Callable | None = None,
    trust: bool = False,
    shuffle: bool = False,
    seed: int | None = None,
    limit: int | None = None,
    cache_dir: str | None = None,
) -> Dataset
MemoryDataset(samples: list[Sample]) -> Dataset

FieldSpec(
    input: str = "input",
    target: str = "target",
    id: str | None = None,
    choices: str | None = None,
    metadata: list[str] | type[BaseModel] | None = None,
)
```

## Logging: `inspect_ai.log`

```python
list_eval_logs(log_dir: str | None = None, recursive: bool = True) -> list[EvalLogInfo]
read_eval_log(log_file: str, header_only: bool = False) -> EvalLog
read_eval_log_samples(log_file: str) -> Iterator[EvalSample]
read_eval_log_sample(log_file: str, id: str | int, epoch: int = 1) -> EvalSample
write_eval_log(log: EvalLog, log_file: str | None = None) -> str
edit_score(log, sample_id, score_name, edit: ScoreEdit) -> None
recompute_metrics(log: EvalLog) -> None
```

### EvalLog Structure
```python
class EvalLog:
    version: int
    status: str           # "started", "success", "error"
    eval: EvalSpec
    plan: EvalPlan
    results: EvalResults
    stats: EvalStats
    error: EvalError | None
    tags: list[str]
    metadata: dict[str, Any]
    samples: list[EvalSample]
```

## Utilities: `inspect_ai.util`

```python
from inspect_ai.util import (
    sandbox,              # Access sandbox environment
    subprocess,           # Async subprocess execution
    resource,             # Load from string/file/URL
    concurrency,          # Named concurrency gate
    store_as,             # Typed sample store
    StoreModel,           # Base class for store models
    Store,                # Raw store access
    span,                 # Transcript grouping
    collect,              # Parallel async collection
    background,           # Background task execution
    sandbox_service,      # Expose methods to sandbox
    trace_action,         # Custom tracing
    trace_message,        # Trace events
    input_screen,         # Interactive input (Rich console)
)
```
