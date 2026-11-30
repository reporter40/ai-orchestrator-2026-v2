"""Regression tests for safe self-improvement behavior."""

import sys
import types
import unittest
from types import SimpleNamespace

# The tests exercise orchestration safety gates, not LiteLLM networking.
llm_router_stub = types.ModuleType("llm_router")
llm_router_stub.LiteLLMClient = object
sys.modules.setdefault("llm_router", llm_router_stub)

from dspy_optimizer import PromptOptimizer, prompt_quality_metric
from orchestrator import OrchestratorGraph
from state_types import ContextState, EvaluationResult


class FakeAgent:
    agent_id = "creative"
    agent_role = "Creative agent"
    system_instruction = "Original instruction"

    def __init__(self):
        self.update_calls = 0

    async def update_instruction(self, *_args, **_kwargs):
        self.update_calls += 1


class SelfImprovementSafetyTests(unittest.IsolatedAsyncioTestCase):
    def test_prompt_metric_rewards_reference_match_not_length_keywords(self):
        example = SimpleNamespace(optimized_prompt="Use only verified sources")
        good = SimpleNamespace(optimized_prompt="Use only verified sources")
        long_but_unrelated = SimpleNamespace(
            optimized_prompt="role task output format instruction step example " * 10
        )

        self.assertEqual(prompt_quality_metric(example, good), 1.0)
        self.assertEqual(prompt_quality_metric(example, long_but_unrelated), 0.0)

    def test_failure_analysis_handles_missing_breakdown_field(self):
        optimizer = PromptOptimizer.__new__(PromptOptimizer)
        state = ContextState(
            current_score=0.3,
            evaluation=EvaluationResult(task_fulfillment=0.3),
        )

        analysis = optimizer._analyze_failure(state, "task_fulfillment")

        self.assertIn("Missing parts: []", analysis)

    async def test_exhausted_iterations_are_not_approved(self):
        async def router(state):
            return state

        async def generator(state):
            state.prompt_chain.append({"agent_id": "creative", "generated_text": "draft"})
            return state

        async def evaluator(state):
            state.evaluation = EvaluationResult(
                task_fulfillment=0.2,
                rag_accuracy=0.2,
                approved=False,
            )
            return state

        async def optimizer(state):
            return state

        graph = OrchestratorGraph(router, generator, evaluator, optimizer)
        graph.max_iterations = 2

        result = await graph.run(ContextState(request="test request"))

        self.assertFalse(result.approved)
        self.assertEqual(
            result.memory_kv["approval_status"], "rejected_after_max_iterations"
        )

    async def test_instruction_change_is_staged_not_applied(self):
        optimizer = PromptOptimizer.__new__(PromptOptimizer)
        optimizer._dspy_configured = False

        async def optimized_text(_state):
            return "candidate prompt"

        async def improved_instruction(**_kwargs):
            return "Proposed instruction"

        optimizer.optimize = optimized_text
        optimizer._generate_improved_instruction = improved_instruction

        agent = FakeAgent()
        state = ContextState(
            request="test request",
            current_score=0.4,
            prompt_chain=[
                {"agent_id": "creative", "generated_text": "failed draft"}
            ],
            evaluation=EvaluationResult(
                task_fulfillment=0.4,
                rag_accuracy=0.2,
                hallucination_penalty=0.0,
            ),
        )

        result = await optimizer.optimize_prompt(state, agents={"creative": agent})

        self.assertEqual(agent.update_calls, 0)
        self.assertEqual(agent.system_instruction, "Original instruction")
        self.assertEqual(
            result.memory_kv["instruction_candidates"][0]["proposed_instruction"],
            "Proposed instruction",
        )
        self.assertEqual(
            result.memory_kv["instruction_candidates"][0]["status"],
            "pending_review",
        )


if __name__ == "__main__":
    unittest.main()
