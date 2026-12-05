# VectorTrade Workspace Agent Rules

## Project-Local Skills Activation Policy

The following 5 skills are installed strictly inside this workspace under `.agent/skills/`:
- `quant-analyst`
- `backtesting-frameworks`
- `goal-loop`
- `python-pro`
- `code-review-ai-ai-review`

### Strict Activation Boundaries
- These 5 skills **MUST ONLY** be activated when the user explicitly asks to do something related to:
  - **stocks**
  - **trading strategies**
  - **market data**
  - **backtesting**
  - **quantitative analysis**
- **NEVER** activate or apply any of these 5 skills for unrelated tasks (such as general UI/frontend styling, desktop tray/launcher scripts, deployment/SSH/batch tooling, general documentation, or unrelated utilities).
