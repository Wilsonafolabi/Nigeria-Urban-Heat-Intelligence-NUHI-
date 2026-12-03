# Paper 2: Production Architecture, Multi-Agent Orchestration & Deployment

**Title:** Design and Deployment of a Verified Multi-Agent Urban Heat Intelligence System for Municipal Decision Support in Nigeria

## Core Scope & Contributions
- **End-to-End Inference Service:** Production FastAPI microservice serving the trained LightGBM + LSTM ensemble and PPO allocation policy over historical and incoming meteorological feeds.
- **Runtime JEV Audit & Persistence Layer:** Dockerized PostgreSQL database persisting full run lineage, forecast histories, allocation histories, and deterministic JEV evidence/verdict logs before any downstream exposure.
- **Multi-Agent Orchestration & Grounded Explanations:** LangGraph workflow integrating Groq-hosted LLMs strictly downstream of JEV verification—translating verified numerical allocations into natural-language municipal briefings and interactive "what-if" planner queries without allowing the LLM to modify numerical resource decisions.
- **MLOps, LLMOps & System Benchmarks:** Experiment tracking (MLflow), prompt/trace observability (LangSmith), seasonal distribution-drift monitoring (Harmattan/wet-season transitions), and system-level evaluation (end-to-end API latency, database throughput, fault recovery, and explanation grounding faithfulness).
