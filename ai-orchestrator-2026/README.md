# AI Orchestrator 2026

## Deployment
- **Server**: 192.168.1.42
- **Path**: /Users/myversiya/projects/ai-orchestrator-2026
- **Managed by**: Uvicorn (local server on port 8000)
- **Status**: Migrated 12.03.2026
- **Previous**: Antigravity (deprecated, stopped 12.03.2026)

## Overview
AI Orchestrator 2026 is a self-improving, multi-agent system designed to optimize and refine prompts through a sophisticated orchestration loop. It utilizes a Mixture of Experts (MoE) architecture, integrated evaluation benchmarks, and an adaptive learning engine.

### Key Features (V2 Adaptive Engine)
- **Agent Registry**: Dynamic management of specialized agents (Creative, Structural, Tone, Security) stored in ChromaDB.
- **Self-Improvement Loop**: Automated agent instruction optimization based on performance feedback using DSPy.
- **Parallel MoE**: Simultaneous generation of draft variations by multiple experts.
- **Red-Teaming**: Integrated `AdversaryAgent` for security and edge-case testing.
- **Hybrid Memory**: Vector-based semantic search (ChromaDB) for RAG context and approved prompt versions.
- **Modern Web UI**: Real-time orchestration monitoring, agent management, and version history.

## Tech Stack
- **Languages**: Python 3.12, JavaScript (Vanilla)
- **Frameworks**: FastAPI, LiteLLM, DSPy
- **Database**: ChromaDB (Vector), SQLite (Relational)
- **Observability**: OpenTelemetry
- **Styling**: CSS with modern glassmorphism and responsiveness

## Quick Start

### Installation
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Running the Server
```bash
python server.py
```
Open `http://localhost:8000` in your browser.

### Using the CLI
```bash
python main.py --interactive
```

## Architecture
The system follows a state-machine based orchestration flow:
1. **Router**: Analyzes the request and selects the best agents/strategy.
2. **MoE Pool**: Parallel agents generate draft variations.
3. **Evaluator**: Judges the output against requirements and RAG context.
4. **Optimizer**: Rewrites prompts or improves agent instructions if scores are low.
5. **Red-Team**: Final security audit before delivery.

## Agent Management
You can manage the **Agent Registry** directly from the "Agents" tab in the Web UI or via CLI:
- List agents: `python main.py --list-agents`
- Add agent: `python main.py --add-agent '{"name": "...", "role": "...", ...}'`

## Self-improvement safety

- Low evaluator scores produce a **pending instruction candidate** in the session state; they do not change an agent's active instruction.
- Instruction candidates require separate review and validation before application.
- If the iteration limit is reached without approval, the run remains unapproved (`approval_status=rejected_after_max_iterations`).
- DSPy optimization uses a reference-overlap metric and falls back to the LLM path until at least three validated examples are available; synthetic examples are not treated as evidence of quality.
- `instruction_eval.evaluate_instruction_candidate` compares baseline and candidate results on the same case IDs. It requires at least three paired cases, evaluator approval for every candidate case, a mean score gain of at least 0.02, no per-case drop beyond 0.05, and no hallucination-penalty rise above 0.02. This is a fail-closed evaluation utility; it does not apply instructions or replace human review.
- Run the focused safety regression tests with `python -m unittest discover -s tests -v` from this directory.

---
*Created by Antigravity (Google Deepmind) for the AI Orchestrator 2026 Project.*
