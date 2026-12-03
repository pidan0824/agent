import json
import unittest
from agent_simulation import PROJECT_ROOT
from agent_simulation.datasets.runtime_query_scenes import runtime_query_cases
from agent_simulation.evaluation.star_requests import validate_case, request_for
from agent_simulation.evaluation.star_official import run_round, training_rows, preference_candidates
from agent_simulation.agents.schemas import validate_arguments


class RuntimeQueryCoverageTests(unittest.TestCase):
    def cases(self):
        config = json.loads((PROJECT_ROOT / "configs/cot_coverage.json").read_text())
        return runtime_query_cases(config["runtime_query_scenarios"])

    def test_public_runtime_contract_supports_all_actions(self):
        cases = self.cases()
        self.assertEqual(len(cases), 6)
        self.assertEqual({c["scenario"] for c in cases}, {"query_wait", "query_exit"})
        for case in cases:
            validate_case(case)
            schema = case["direct_request"]["final_schema"]
            for action in ({"query": "雨鞋"}, {"action": "no_action"}, {"action": "exit"}):
                validate_arguments(action, schema)
            public = json.dumps(case["student_request"]["messages"], ensure_ascii=False)
            self.assertNotIn("目标动作为", public)
            condition = request_for(case, "answer_conditioned")["messages"][-1]["content"]
            self.assertIn("本模拟场景的目标动作为", condition)
            self.assertIn("等待或结束", condition)

    def test_query_controls_are_valid_and_separate_from_semantic_similarity(self):
        from agent_simulation.evaluation.micro.behavior_prediction import summarize
        rows = [
            dict(sample_id="search", stage="query", status="ok", target={"query": "鞋"}, prediction={"query": "鞋"}),
            dict(sample_id="wait", stage="query", status="ok", target={"action": "no_action"}, prediction={"action": "no_action"}),
            dict(sample_id="exit", stage="query", status="ok", target={"action": "exit"}, prediction={"action": "no_action"}),
            dict(sample_id="failed", stage="query", status="invalid", target={"query": "包"}, prediction=None),
        ]
        metrics = summarize(rows)["query"]
        self.assertEqual((metrics["valid"], metrics["invalid"]), (3, 1))
        self.assertEqual((metrics["search_requests"], metrics["control_requests"]), (2, 2))
        self.assertEqual(metrics["end_to_end_semantic_similarity_mean"], .5)
        self.assertEqual(metrics["query_control_accuracy"], .5)
        self.assertEqual(set(metrics["semantic_similarity_by_sample"]), {"search", "failed"})

    def test_official_fallback_export_preserves_synthetic_provenance(self):
        case = self.cases()[0]
        calls = []
        def generate(request, task_id):
            calls.append(request)
            action = {"query": "A4板夹"} if len(calls) == 1 else case["target"]
            value = {"rationale": {"stimulus": "仍需可立式板夹。",
                "knowledge": "刚看的款式都是平板。",
                "evaluation": "需求未完成，留待商品更新后继续比较。",
                "evidence_refs": {"stimulus": ["long_term_memory"],
                    "knowledge": ["short_term_memory"], "evaluation": ["long_term_memory"]}},
                "action": action}
            return {"role": "assistant", "content": json.dumps(value, ensure_ascii=False)}, None
        result = run_round([case], generate)
        row, = training_rows([case], result["selected"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(row["supervision_source"], "synthetic_runtime")
        self.assertEqual(row["scenario_provenance"], case["scenario_provenance"])
        self.assertEqual(row["messages"][:-1], case["student_request"]["messages"])
        pair, = preference_candidates([case], result)
        self.assertEqual(pair["preference_basis"], "scenario_control_action")
        self.assertEqual(pair["preference_status"], "action_preference")
        self.assertEqual(pair["supervision_source"], "synthetic_runtime")


if __name__ == "__main__":
    unittest.main()
