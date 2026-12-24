# `agent_guide`

Defined in `mboostrs.agent_docs`; exported as `mboostrs.agent.agent_guide`.


*Function*

```python
agent_guide(
    topic: str | None = None,
    path_only: bool = False,
    task: str | None = None
) -> str
```

Return the agent skill text, a topic section, a task page, or a file path.

`topic=None` returns the full workflow (`SKILL.md`); `"index"`
lists the topics and the worked examples; `"tasks"` lists the tasks
with their entry calls; a topic name returns that section;
`"example:<name>"` returns a worked analysis. `task="<task>"` returns
that task's page: its calls in order with their signatures, the
decisions it forces, and the topics behind them. `path_only=True`
returns the file's path instead of its text (for `"index"`, the topics
directory); a task page and the menu are assembled, so they have none.

Point an agent at it before its first fit:

```python
import mboostrs
print(mboostrs.agent.agent_guide("tasks"))
print(mboostrs.agent.agent_guide(task="panel"))
```


**Exceptions raised in the body**

Found by reading the function's `raise` statements; conditions are in the source.

- `ValueError`

Source: [`python/mboostrs/agent_docs/__init__.py` lines 250-294](https://github.com/fcela/mboostrs/blob/main/python/mboostrs/agent_docs/__init__.py#L250-L294)
