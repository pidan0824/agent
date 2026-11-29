"""Input-only explainability gates, claim truth checks, and opt-in backward compatibility."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_simulation.agents.schemas import validate_arguments
from agent_simulation.evaluation.evidence_assessment import *
from agent_simulation.evaluation.teacher_modes import prepare_teacher_request, student_training_messages
from agent_simulation.tests.evaluation import test_teacher_modes as fixtures
from agent_simulation.tests.evaluation.test_seller_readable import context as seller_context
from experiments.cot_sft_pilot import decision_request


class EvidenceAssessmentTests(unittest.TestCase):
    def customer(self):
        c,t,r=fixtures.TeacherModeTests().customer()
        r["messages"].insert(0,{"role":"system","content":"test instructions"})
        return t,assessment_student_request(r,"customer")

    def seller(self):
        c=seller_context()
        request=decision_request({"role":"seller","stage":"seller","context":c},"concise")
        return c,assessment_student_request(request,"seller")

    def view(self):
        return {"query":"红色真皮鞋","candidate_context":[
            {"item_id":1,"attributes":{"item_title":"红色真皮鞋","brand_name":"A","category_level3_name":"板鞋"}},
            {"item_id":2,"attributes":{"item_title":"蓝色布鞋","brand_name":"B","category_level3_name":"帆布鞋"}}],
            "history_events":[{"event_id":"event:1","clicked_items":[{"item_id":1,"brand_name":"A","category_level3_name":"板鞋"}],"purchased_items":[]}],
            "prior_interacted_products":{"products":[]}}

    def test_pairwise_gate_records_direction_without_teacher_output(self):
        v=self.view();a={"clicked_item_ids":[1],"purchased_item_ids":[]}
        gate=scene_gate(v,a,"customer")
        self.assertEqual(gate["status"],"explainable")
        self.assertTrue(any(s["kind"]=="same_id_history_click" and s["supports_item_id"]==1 for s in gate["signals"]))
        # A real contrast can oppose a supplied target; the gate does not claim target correctness.
        opposite=scene_gate(v,{"clicked_item_ids":[2],"purchased_item_ids":[]},"customer")
        self.assertEqual(opposite["status"],"explainable")
        self.assertTrue(any(s["supports_item_id"]==1 for s in opposite["signals"]))

    def test_all_distractors_need_contrast_and_no_action_does_not_prove_rejection(self):
        v=self.view()
        v["candidate_context"].append({"item_id":3,"attributes":deepcopy(v["candidate_context"][0]["attributes"])})
        v["history_events"][0]["clicked_items"].append({"item_id":3,"brand_name":"A","category_level3_name":"板鞋"})
        self.assertEqual(scene_gate(v,{"clicked_item_ids":[1],"purchased_item_ids":[]},"customer")["status"],"ambiguous")
        no_action=scene_gate(v,{"clicked_item_ids":[],"purchased_item_ids":[]},"customer")
        self.assertEqual(no_action["status"],"explainable")
        self.assertIn("do not prove no click",no_action["note"])

    def test_unknown_brands_categories_do_not_create_preference(self):
        v=self.view()
        for c in v["candidate_context"]:
            c["attributes"].update(item_title="同样的鞋",brand_name="无品牌",category_level3_name="UNKNOWN")
        v["query"]="别的";v["history_events"]=[]
        self.assertEqual(scene_gate(v,{"clicked_item_ids":[1],"purchased_item_ids":[]},"customer")["status"],"ambiguous")

    def test_snapshot_event_overlap_is_not_added(self):
        v=self.view()
        v["prior_interacted_products"]["products"]=[{"item_id":1,"click_occurrences":6,"purchase_occurrences":1}]
        h=history_index(v)[1]
        self.assertTrue(h["click"]);self.assertTrue(h["purchase"])
        self.assertNotIn("click_count",h)

    def test_seller_threshold_and_real_shop_denominator(self):
        _,r=self.seller();v=visible_input(r);p=v["owned_products"][0]
        p["quote"]["valid_quote_observation_count"]=2
        p["shop"].update(denominator_known_previous_quote=0,up_products=0,down_products=0)
        self.assertEqual(scene_gate(v,{},"seller")["status"],"ambiguous")
        p["quote"]["valid_quote_observation_count"]=3
        self.assertEqual(scene_gate(v,{},"seller")["status"],"explainable")
        p["quote"]["valid_quote_observation_count"]=1
        p["shop"].update(denominator_known_previous_quote=4,up_products=1)
        self.assertEqual(scene_gate(v,{},"seller")["status"],"explainable")

    def test_history_click_not_purchase_and_title_negative(self):
        v=self.view()
        good={"claims":[{"type":"history_action","item_id":1,"action":"click"},
                        {"type":"candidate_title_has","item_id":1,"term":"红色"},
                        {"type":"candidate_title_lacks","item_id":2,"term":"红色"}]}
        self.assertEqual(validate_claims(good,v,"customer"),[])
        good["claims"][0]["action"]="purchase"
        self.assertIn("claim_0:history_action_mismatch",validate_claims(good,v,"customer"))
        good["claims"][2]["term"]="布鞋"
        self.assertIn("claim_2:candidate_title_lacks_mismatch",validate_claims(good,v,"customer"))

    def test_hidden_ids_and_role_inappropriate_claims_rejected(self):
        v=self.view()
        for claim in ({"type":"history_action","item_id":99,"action":"click"},
                      {"type":"observation_count","n":3},
                      {"type":"candidate_title_has","item_id":1,"term":""}):
            self.assertEqual(validate_claims({"claims":[claim]},v,"customer"),["invalid_claims_schema"])

    def test_observation_and_shop_claim_values(self):
        _,r=self.seller();v=visible_input(r);p=v["owned_products"][0]
        n=p["quote"]["valid_quote_observation_count"];s=p["shop"]
        value={"claims":[{"type":"observation_count","n":n},{"type":"shop_change","up":s["up_products"],"down":s["down_products"],"denominator":s["denominator_known_previous_quote"]}]}
        self.assertEqual(validate_claims(value,v,"seller"),[])
        value["claims"][0]["n"]=n+1;value["claims"][1]["denominator"]+=1
        self.assertEqual(len(validate_claims(value,v,"seller")),2)

    def test_single_observation_and_missing_alignment(self):
        _,r=self.seller();v=visible_input(r);p=v["owned_products"][0]
        p["quote"]["valid_quote_observation_count"]=1
        text={"hypothesis":"长期保持报价","claims":[{"type":"observation_count","n":1}]}
        self.assertIn("unsupported_long_term",text_checks(text,v,"seller"))
        p["quote"]["valid_quote_observation_count"]=3
        self.assertIn("unsupported_long_term",text_checks(text,v,"seller"))
        text["claims"][0]["n"]=3
        self.assertEqual(text_checks(text,v,"seller"),[])
        text.pop("claims")
        self.assertEqual(text_checks(text,v,"seller",replay=True),[])
        self.assertEqual(validate_claims(text,v,"seller"),["missing_claims"])

    def test_result_reversal_currency_and_legitimate_history(self):
        v=self.view()
        self.assertIn("action_condition",text_checks({"evaluation":"当前动作设定的880说明新的策略"},v,"customer"))
        self.assertIn("outcome_as_evidence",text_checks({"evaluation":"商品仍被点击和购买，说明信誉较好"},v,"customer"))
        self.assertIn("unconfirmed_currency",text_checks({"evaluation":"价格690元"},v,"customer"))
        self.assertNotIn("outcome_as_evidence",text_checks({"knowledge":"该商品历史中被点击6次并购买1次，说明用户熟悉"},v,"customer"))

    def test_old_prose_purchase_and_negative_title_probes(self):
        v=self.view();a={"clicked_item_ids":[1],"purchased_item_ids":[]}
        self.assertIn("prose_click_miswritten_as_purchase",legacy_text_probes({"knowledge":"历史event:1中购买的鞋"},v,"customer",a))
        self.assertIn("prose_false_candidate_title_lacks",legacy_text_probes({"evaluation":"商品2未明确标注‘布鞋’"},v,"customer",a))
        v["history_events"][0]["purchased_items"]=[{"item_id":1}]
        self.assertIn("prose_false_no_purchase_history",legacy_text_probes({"stimulus":"此前用户未有购买记录"},v,"customer",a))

    def test_new_request_preserves_user_observations_and_action_space(self):
        c,t,r=fixtures.TeacherModeTests().customer();r["messages"].insert(0,{"role":"system","content":"test instructions"});before=deepcopy(r)
        student=assessment_student_request(r,"customer")
        self.assertEqual(r,before)
        self.assertEqual(student["messages"][1:],r["messages"][1:])
        self.assertEqual(student["final_schema"]["properties"]["action"],r["final_schema"]["properties"]["action"])
        teacher=prepare_teacher_request(student,t["final_action"],role="customer",mode="answer_conditioned")
        self.assertEqual(teacher["messages"][:-1],student["messages"])
        self.assertEqual(prepare_teacher_request(r,t["final_action"],role="customer",mode="blind"),r)
        self.assertNotIn("claims",r["final_schema"]["properties"]["rationale"]["properties"])

    def test_new_teacher_roundtrip_strips_only_private_target(self):
        t,student=self.customer();view=visible_input(student)
        candidate=view["candidate_context"][0]
        t["rationale"]["claims"]=[{"type":"candidate_title_has","item_id":candidate["item_id"],"term":candidate["attributes"]["item_title"][:2]}]
        # A new protocol remains blocked if claims/text or explainability fail.
        t.update(student_request=student,student_messages=student["messages"],role="customer",generation_mode="answer_conditioned",rationale_protocol=VERSION)
        teacher=prepare_teacher_request(student,t["final_action"],role="customer",mode="answer_conditioned")
        t["messages"]=teacher["messages"]+[{"role":"assistant","content":json.dumps({"rationale":t["rationale"],"action":t["final_action"]})}]
        from agent_simulation.evaluation.customer_evidence import check_evidence
        self.assertTrue(check_evidence(t)["accepted"],check_evidence(t))
        if scene_gate(view,t["final_action"],"customer")["status"]=="explainable":
            messages=student_training_messages(t,t["final_action"])
            self.assertEqual(messages[:-1],student["messages"])
        else:
            with self.assertRaisesRegex(ValueError,"Ambiguous"):
                student_training_messages(t,t["final_action"])

    def test_seller_lists_evidence_before_hypothesis(self):
        _,request=self.seller()
        properties=list(request["final_schema"]["properties"]["rationale"]["properties"])
        self.assertEqual(properties,["claims","evidence","hypothesis","uncertainty"])

    def test_short_unique_outgoing_claims_preserve_old_six_claim_reading(self):
        _,request=self.customer()
        schema=request["final_schema"]["properties"]["rationale"]["properties"]["claims"]
        self.assertEqual(schema["maxItems"],3)
        self.assertTrue(schema["uniqueItems"])
        for branch in schema["items"]["oneOf"]:
            if "term" in branch["properties"]:
                self.assertEqual(branch["properties"]["term"]["maxLength"],16)
        _,seller=self.seller()
        self.assertEqual(seller["final_schema"]["properties"]["rationale"]["properties"]["claims"]["maxItems"],2)
        view=self.view()
        item={"type":"history_action","item_id":1,"action":"click"}
        old={"claims":[deepcopy(item) for _ in range(6)]}
        self.assertEqual(validate_claims(old,view,"customer"),[])
        narrowed=claims_schema(view,"customer")
        narrowed.update(maxItems=3,uniqueItems=True)
        self.assertEqual(validate_claims(old,view,"customer",declared_schema=narrowed),["invalid_claims_schema"])
        self.assertEqual(validate_claims({"claims":[item,item]},view,"customer",declared_schema=narrowed),["invalid_claims_schema"])
