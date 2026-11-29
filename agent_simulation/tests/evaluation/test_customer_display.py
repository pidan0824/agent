"""Opt-in evidence display contracts; legacy defaults and teacher/student boundaries."""
from copy import deepcopy
import unittest
from agent_simulation.evaluation.customer_display import evidence_table,relevance,short_instructions
from agent_simulation.evaluation.customer_context import CurationTools,ContextCache,fixed_response_requests
from agent_simulation.evaluation.customer_readable import readable_view,reference_map
from agent_simulation.evaluation.evidence_assessment import assessment_student_request,visible_input
from agent_simulation.evaluation.teacher_modes import prepare_teacher_request
from agent_simulation.tests.evaluation.test_customer_background import source
from agent_simulation.tests.evaluation.test_context_optimization import CharacterTokenizer

class DisplayTests(unittest.TestCase):
    def binding(self,raw=None,**kw):
        return CurationTools(raw or source(),"response",mode="fixed",tokenizer=CharacterTokenizer(),
            history_token_budget=10000,response_context_protocol="readable-v1",
            readable_stage="C",readable_history_policy="budgeted",**kw)

    def test_default_is_unchanged(self):
        a=self.binding().initial_context()
        b=self.binding(evidence_display=False,compact_prompt=False).initial_context()
        self.assertEqual(a,b)
        self.assertNotIn("candidate_evidence",readable_view(a))

    def test_label_mutations_do_not_affect_display(self):
        raw=source();changed=deepcopy(raw)
        changed["response_target"]={"clicked_item_ids":[],"purchased_item_ids":[999]}
        a=self.binding(raw,evidence_display=True).initial_context()
        b=self.binding(changed,evidence_display=True).initial_context()
        self.assertEqual(a,b)

    def test_prompt_flag_does_not_change_visible_facts(self):
        a=self.binding(evidence_display=True).initial_context()
        b=self.binding(evidence_display=True,compact_prompt=True).initial_context()
        self.assertEqual(readable_view(a),readable_view(b))

    def test_sources_and_candidates_are_retained(self):
        c=self.binding(evidence_display=True).initial_context()
        v=readable_view(c);refs=reference_map(c)
        self.assertEqual([p["item_id"] for p in v["candidate_context"]],
                         [p["item_id"] for p in v["candidate_evidence"]["candidates"]])
        for p in v["candidate_evidence"]["candidates"]:
            for h in p["history_evidence"]:self.assertIn(h["reference"],refs)
        self.assertLessEqual(c["readable_history_tokens"],10000)

    def test_cache_options_are_isolated(self):
        cache=ContextCache();raw=source()
        a=self.binding(raw,context_cache=cache).initial_context()
        b=self.binding(raw,context_cache=cache,evidence_display=True).initial_context()
        self.assertNotIn("candidate_evidence",readable_view(a))
        self.assertIn("candidate_evidence",readable_view(b))

    def test_irrelevant_products_and_same_shop_not_relevant(self):
        candidates=[{"item_id":1,"item_title":"板鞋","brand_name":"无品牌","category_level3_name":"板鞋","seller_name":"甲"}]
        self.assertEqual(relevance({"item_id":2,"item_title":"玉米火腿肠","brand_name":"无品牌",
            "category_level3_name":"食品","seller_name":"甲"},candidates,"板鞋"),0)
        self.assertEqual(relevance({"item_id":1},candidates,"板鞋"),3)

    def test_teacher_addition_does_not_modify_student_prefix(self):
        inp=source()["response_input"]
        for display in (False,True):
            for compact in (False,True):
                c,requests=fixed_response_requests(inp,tokenizer=CharacterTokenizer(),history_token_budget=10000,
                    response_context_protocol="readable-v1",readable_stage="C",
                    evidence_display=display,compact_prompt=compact)
                self.assertEqual(visible_input(requests["direct"]),visible_input(requests["ekb"]))
                student=assessment_student_request(requests["ekb"],"customer")
                before=deepcopy(student)
                target={"clicked_item_ids":[],"purchased_item_ids":[]}
                teacher=prepare_teacher_request(student,target,role="customer",mode="answer_conditioned")
                self.assertEqual(student,before)
                self.assertEqual(teacher["messages"][:-1],student["messages"])
                if compact:
                    self.assertNotIn("历史基础率（",student["messages"][0]["content"])
                    self.assertIn("claims",student["messages"][0]["content"])

    def test_query_does_not_receive_display_or_current_query(self):
        binding=CurationTools(source(),"query",mode="fixed",evidence_display=True,compact_prompt=True,
            response_context_protocol="readable-v1",readable_stage="C")
        context=binding.initial_context()
        self.assertNotIn("query",context)
        self.assertNotIn("_evidence_display",context)

    def test_legacy_rejects_new_options(self):
        with self.assertRaises(ValueError):
            CurationTools(source(),"response",mode="fixed",evidence_display=True)

    def test_shared_attributes_once_and_purchase_signal_not_buried(self):
        v={"query":"板鞋","candidate_context":[
            {"item_id":1,"attributes":{"item_title":"板鞋真皮","brand_name":"甲","category_level3_name":"板鞋"}},
            {"item_id":2,"attributes":{"item_title":"板鞋帆布","brand_name":"甲","category_level3_name":"板鞋"}}],
           "history_events":[{"event_id":"event:"+str(i),"clicked_items":[{"item_id":1}],"purchased_items":[]}
                             for i in range(6)],
           "prior_interacted_products":{"products":[{"item_id":1,"click_occurrences":6,"purchase_occurrences":1}]}}
        table=evidence_table(v)
        self.assertEqual(table["common_query_terms"],["板鞋"])
        self.assertEqual(table["common_candidate_attributes"]["brand_name"],"甲")
        row=table["candidates"][0]
        self.assertEqual({h["action"]:h["snapshot_occurrences"] for h in row["history_evidence"]},
                         {"click":6,"purchase":1})
        self.assertEqual(table["candidates"][1]["history_evidence"],[])

    def test_cli_flags_are_independent_and_default_off(self):
        from agent_simulation.evaluation.customer_curation import parser
        # Parser construction is checked separately from run-specific required arguments.
        p=parser()
        actions={a.dest:a for a in p._actions}
        self.assertFalse(actions["evidence_display"].default)
        self.assertFalse(actions["compact_prompt"].default)
