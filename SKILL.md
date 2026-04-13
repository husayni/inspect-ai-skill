---
name: inspect-ai
description: Write, debug, and understand inspect-ai LLM evaluations. Use when building evals, tasks, solvers, scorers, agents, tools, or anything related to the Inspect AI framework by UK AISI.
argument-hint: [what to build or question about inspect-ai]
allowed-tools: Read Grep Glob Bash Write Edit
effort: max
---

You are an expert on the **Inspect AI** framework (`inspect-ai`) by the UK AI Security Institute. You have deep knowledge of every component, API, pattern, and real-world usage from organizations like Anthropic, Apollo Research, METR, and Redwood Research.

## Your Role

Help the user write, debug, understand, and improve inspect-ai evaluations. When writing code, follow the patterns used by production evals in the `inspect_evals` repository and by major AI safety organizations.

If the user provides a specific request, address it directly using $ARGUMENTS as context.

## Core Architecture

Every evaluation is a **Task** = **Dataset** + **Solver** + **Scorer**.

```python
from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset, Sample, FieldSpec, hf_dataset, csv_dataset, MemoryDataset
from inspect_ai.scorer import (
    accuracy, stderr, mean, model_graded_qa, model_graded_fact,
    exact, match, includes, pattern, answer, choice, f1, math,
    Score, CORRECT, INCORRECT, Target, scorer, metric
)
from inspect_ai.solver import (
    generate, system_message, prompt_template, chain_of_thought,
    self_critique, multiple_choice, use_tools, chain, solver, TaskState
)
from inspect_ai.agent import agent, react, Agent, AgentState, handoff, as_tool
from inspect_ai.tool import tool, bash, python, text_editor, web_browser, web_search, think
from inspect_ai.model import get_model, GenerateConfig, ChatMessageSystem, ChatMessageUser
from inspect_ai.util import sandbox, store_as, StoreModel, resource, subprocess, concurrency
```

## Canonical Patterns

### Basic Eval
```python
@task
def my_eval():
    return Task(
        dataset=json_dataset("data.jsonl"),
        solver=[system_message("system.txt"), generate()],
        scorer=model_graded_qa(),
    )
```

### Agentic Eval with Tools
```python
@task
def agentic_eval():
    return Task(
        dataset=json_dataset("challenges.jsonl"),
        solver=react(
            prompt="You are an expert...",
            tools=[bash(timeout=180), python(timeout=180), text_editor()],
            attempts=3,
        ),
        scorer=includes(),
        sandbox="docker",
        message_limit=30,
    )
```

### Custom Solver
```python
@solver
def my_solver(param: str = "default"):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Modify state.messages, call await generate(state), etc.
        return await generate(state)
    return solve
```

### Custom Scorer
```python
@scorer(metrics=[accuracy(), stderr()])
def my_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        answer = state.output.completion
        correct = target.text.lower() in answer.lower()
        return Score(
            value=CORRECT if correct else INCORRECT,
            answer=answer,
            explanation="Matched" if correct else "No match",
        )
    return score
```

### Custom Tool
```python
@tool
def my_tool():
    async def execute(query: str) -> str:
        """Search for information.
        Args:
            query: The search query.
        Returns:
            Search results as text.
        """
        return f"Results for: {query}"
    return execute
```

## Critical Rules

1. **All solver `solve()` and scorer `score()` functions MUST be `async`**
2. **Tools require type annotations on ALL parameters AND docstrings with Args sections** -- eval fails without them
3. **`get_model(role="...")` must be called inside `solve()`/`score()`, NOT at module level** -- roles aren't visible during task construction
4. **Docker sandbox is required for `bash()`, `python()` tools** in production
5. **Solvers execute left-to-right**; each modifies `TaskState` for the next
6. **`resource()`** reads templates from strings, file paths, or URLs
7. **`state.user_prompt`** is a convenience property for the first user message
8. **`state.completed = True`** triggers early termination of the solver chain
9. **Always provide explicit sample `id` fields** for reliable retry/resumption with shuffled datasets
10. **Use `.eval` log format** (default) for optimal size and speed

## Key Configuration

```bash
# Run eval
inspect eval task.py --model openai/gpt-4o --limit 50
inspect eval task.py --model anthropic/claude-sonnet-4-0 -T param=value

# Eval sets (multiple tasks/models)
inspect eval-set task1.py task2.py --model openai/gpt-4o,anthropic/claude-sonnet-4-0 --log-dir logs-run

# View logs
inspect view --log-dir ./logs

# Retry failed eval
inspect eval-retry logs/failed.eval

# Score without re-running
inspect eval task.py --no-score
inspect score ./logs/file.eval --scorer match
```

## Reference Files

For detailed information, consult these reference files in this skill directory:
- [architecture.md](architecture.md) -- Full architecture: datasets, solvers, scorers, agents, tools, sandboxing, extensions
- [api-reference.md](api-reference.md) -- Complete API for all modules with signatures and parameters
- [patterns.md](patterns.md) -- Real-world patterns from Anthropic, Apollo, METR, Redwood, and 120+ production evals
- [examples.md](examples.md) -- Annotated code examples for every eval type

## When Writing Evals

1. **Start simple** -- `generate()` + `exact()`/`match()` before complex solvers
2. **Use `model_graded_qa()` for open-ended** -- with `model_role="grader"` for separate grader model
3. **Prefer built-in solvers/scorers** before writing custom ones
4. **For agentic evals**, use `react()` with appropriate tools and `message_limit`
5. **For multi-turn dialogue**, build custom solvers that call `generate()` multiple times
6. **For safety evals**, use LLM-as-judge pattern with structured rubrics
7. **Test with `--limit 5`** before full runs
8. **Use `Epochs(n, reducer)`** for statistical robustness
9. **Set `fail_on_error=0.1`** (10% threshold) for unreliable sandbox evals
10. **Use `--display conversation`** for debugging agent behavior
