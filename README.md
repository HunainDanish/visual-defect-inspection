# Visual defect inspection (learn from good parts)

![cover](assets/cover.png)

Set up an industrial visual inspection check that learns from good parts only and flags anything abnormal (broken, missing, contaminated, wrong colour or never-seen defects) on product images, then measures escape rate and false-reject rate the way a production line needs. Use for pharma blisters, packaging, PCBs, bottles, labels, castings or any "find the bad ones" image task, especially when few or no defect examples exist.

An agent skill in the open **SKILL.md** format. It works with Claude Code, Codex CLI, Cursor, Gemini CLI, VS Code Copilot and other agents that load skills.

## Install

**Claude Code** (personal skills folder):

```bash
git clone https://github.com/HunainDanish/visual-defect-inspection.git ~/.claude/skills/visual-defect-inspection
```

Windows (PowerShell):

```powershell
git clone https://github.com/HunainDanish/visual-defect-inspection.git "$env:USERPROFILE\.claude\skills\visual-defect-inspection"
```

Other agents: copy this folder into the agent's skills directory. Then just ask your agent for the task; it loads the skill when it fits.

Also on the Agensi marketplace: https://www.agensi.io/creators/hunain-danish

## What's inside

- `SKILL.md` - the instructions your agent follows
- `scripts/defect_inspect.py` - helper script the skill runs

## Author

Hunain Danish - Full-stack & AI engineer. [LinkedIn](https://www.linkedin.com/in/hunaindanish) · [Portfolio](https://hunain-danish.vercel.app)

## License

MIT
