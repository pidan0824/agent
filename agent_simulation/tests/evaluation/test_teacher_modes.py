from copy import deepcopy
import json
import unittest
from agent_simulation.evaluation.teacher_modes import *
from agent_simulation.agents.agentic import teacher_output
from agent_simulation.agents.decisions import action_output
from agent_simulation.evaluation.customer_contract import single_item_schema
from agent_simulation.inference.vllm import _generation_schema
from agent_simulation.tests.evaluation.test_customer_readable import binding,trajectory
from agent_simulation.tests.evaluation.test_seller_readable import context as seller_context,trajectory as seller_trajectory
from agent_simulation.evaluation.customer_readable import reference_map
from agent_simulation.evaluation.seller_quality import check_seller_evidence

class TeacherModeTests(unittest.TestCase):
    def customer(self):
        c=binding("C","budgeted").initial_context();t=trajectory(c)
        schema=constrained_schema(teacher_output([single_item_schema([4])],customer_ekb=True,customer_ekb_version="ekb-compact-v1"),c)
        return c,t,{"messages":t["messages"][:-1],"tools":[],"final_schema":schema}
    def test_visible_customer_ids_and_decoder_conversion(self):
        c,t,r=self.customer()
        for stage in ("stimulus","knowledge","evaluation"):
            v=r["final_schema"]["properties"]["rationale"]["properties"]["evidence_refs"]["properties"][stage]
            self.assertEqual(set(v["items"]["enum"]),set(reference_map(c)))
            self.assertNotIn("snapshot",v["items"]["enum"])
        self.assertIn('"enum"',json.dumps(_generation_schema(r["final_schema"])))
        bad=deepcopy(t["rationale"]);bad["evidence_refs"]["stimulus"]=["query:search"]
        with self.assertRaises(ValueError):validate_arguments({"rationale":bad,"action":t["final_action"]},r["final_schema"])
    def test_folded_snapshot_item_not_allowed(self):
        c,t,r=self.customer()
        hidden=deepcopy(c)
        hidden["facts"]={k:v for k,v in c["facts"].items() if not(v["kind"]=="background" and v["field"]=="item_history" and v["item_id"]==9)}
        schema=constrained_schema(r["final_schema"],hidden)
        self.assertNotIn("item:9",schema["properties"]["rationale"]["properties"]["evidence_refs"]["properties"]["knowledge"]["items"]["enum"])
    def test_legacy_schema_not_changed(self):
        schema=teacher_output([single_item_schema([4])],customer_ekb=True)
        self.assertEqual(schema,constrained_schema(schema,{}))
    def test_conditioning_only_teacher_and_roundtrip_exact_output(self):
        c,t,r=self.customer();target=t["final_action"]
        req=prepare_teacher_request(r,target,role="customer",mode="answer_conditioned")
        self.assertEqual(req["messages"][:-1],r["messages"])
        t.update(role="customer",generation_mode="answer_conditioned",student_request=r,student_messages=r["messages"],
            messages=req["messages"]+[t["messages"][-1]])
        messages=student_training_messages(t,target)
        self.assertEqual(messages[:-1],r["messages"]);self.assertEqual(messages[-1],t["messages"][-1])
    def test_conditioned_action_mismatch_and_appendix_tamper_rejected(self):
        c,t,r=self.customer();target=t["final_action"]
        req=prepare_teacher_request(r,target,role="customer",mode="answer_conditioned")
        t.update(generation_mode="answer_conditioned",student_request=r,student_messages=r["messages"],messages=req["messages"]+[t["messages"][-1]])
        for mutation in ("appendix","target"):
            bad=deepcopy(t)
            if mutation=="appendix":bad["messages"][-2]["content"]+="modified"
            else:bad["final_action"]={"clicked_item_ids":[],"purchased_item_ids":[]}
            with self.assertRaises(ValueError):student_training_messages(bad,target)
    def test_leakage_rules(self):
        for text in ("真实标签是4","答案","已知结果","ground truth","gold action"):
            self.assertTrue(leakage_hits({"evaluation":text}))
        self.assertFalse(leakage_hits({"evaluation":"信息不足以区分；点击和购买均不预测。"}))
    def test_seller_enum_and_old_new_checker(self):
        c=seller_context();t=seller_trajectory(c)
        schema=constrained_schema(teacher_output(action_output("seller",price_ids=[4])["final_schemas"]),c)
        ids=schema["properties"]["rationale"]["properties"]["evidence"]["items"]["properties"]["reference"]["enum"]
        self.assertIn("quote",ids)
        self.assertTrue(check_seller_evidence(t)["accepted"])
        t["rationale"]["evidence"]=[{"reference":"quote","statement":"已有报价观测。"}]
        t["messages"][-1]["content"]=json.dumps({"rationale":t["rationale"],"action":t["final_action"]})
        validate_arguments({"rationale":t["rationale"],"action":t["final_action"]},schema)
        self.assertTrue(check_seller_evidence(t)["accepted"])
        t["rationale"]["evidence"][0]["reference"]="bogus"
        with self.assertRaises(ValueError):validate_arguments({"rationale":t["rationale"],"action":t["final_action"]},schema)

    def test_reviewed_export_keeps_conditioned_marker_and_removes_appendix(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.answer_conditioned import export_reviewed
        from agent_simulation.evaluation.trajectories import digest
        c,t,r=self.customer();target=t["final_action"]
        req=prepare_teacher_request(r,target,role="customer",mode="answer_conditioned")
        t.update(generation_mode="answer_conditioned",student_request=r,student_messages=r["messages"],
                 messages=req["messages"]+[t["messages"][-1]],target=target,source_split="train",partition="fit")
        with TemporaryDirectory() as d:
            root=Path(d);row={"case_id":"c1","role":"customer","generation_mode":"answer_conditioned",
                "trajectory":t,"target":target,"eligible_for_semantic_review":True}
            (root/"outputs.jsonl").write_text(json.dumps(row)+"\n")
            (root/"cases.jsonl").write_text(json.dumps({"case_id":"c1","actor_id":1,"source_request_id":1})+"\n")
            review={"case_id":"c1","messages_sha256":digest(t["messages"]),"verdict":"pass","reviewer":"test fixture","reason":"synthetic fixture only"}
            (root/"reviews.jsonl").write_text(json.dumps(review)+"\n")
            export_reviewed(root,root/"export",root/"reviews.jsonl","customer","answer_conditioned")
            saved=json.loads((root/"export/cot.jsonl").read_text())
            self.assertEqual(saved["generation_mode"],"answer_conditioned")
            self.assertEqual(saved["messages"],r["messages"]+[t["messages"][-1]])
            self.assertEqual(saved["teacher_messages"],t["messages"])
            self.assertNotIn("仅供教师",json.dumps(saved["messages"],ensure_ascii=False))
            from agent_simulation.datasets.trajectory import read_training_records, sft_supervision
            from agent_simulation.tests.training.test_trajectory_supervision import OffsetTokenizer
            encoded=read_training_records(root/"export/cot.jsonl","sft",OffsetTokenizer())
            self.assertEqual(encoded[0]["metadata"]["generation_mode"],"answer_conditioned")
            self.assertGreater(sft_supervision(encoded)["rationale_tokens"],0)
    def test_export_requires_nonzero_reviewed_rationales(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.answer_conditioned import export_reviewed
        with TemporaryDirectory() as d:
            p=Path(d);(p/"outputs.jsonl").write_text("");(p/"reviews.jsonl").write_text("");(p/"cases.jsonl").write_text("")
            with self.assertRaises(ValueError):export_reviewed(p,p/"export",p/"reviews.jsonl","seller","answer_conditioned")
            self.assertFalse((p/"export").exists())

    def test_existing_customer_comparison_removes_only_teacher_appendix(self):
        from agent_simulation.tests.evaluation.test_customer_cot import fixture
        from agent_simulation.evaluation.customer_cot import prepare_comparison
        from agent_simulation.evaluation.trajectories import digest
        records,observed,reviews=fixture()
        t=records[0]["trajectory"]
        request={"messages":deepcopy(t["messages"][:-1]),"tools":[],
                 "final_schema":teacher_output(action_output("response",displayed_ids=t["candidate_item_ids"])["final_schemas"],customer_ekb=True)}
        conditioned=prepare_teacher_request(request,t["final_action"],role="customer",mode="answer_conditioned")
        t.update(generation_mode="answer_conditioned",student_request=request,student_messages=request["messages"],
                 messages=conditioned["messages"]+[t["messages"][-1]])
        reviews["teacher-1"]["messages_sha256"]=digest(t["messages"])
        direct,cot,report,decisions,_=prepare_comparison(records,observed,reviews)
        self.assertEqual(report["rationale_scenes"],1,decisions)
        self.assertEqual(report["generation_mode"],"answer_conditioned")
        self.assertEqual(cot[1]["messages"][:-1],request["messages"])
        self.assertEqual(cot[1]["messages"][-1],t["messages"][-1])
        self.assertEqual(cot[1]["teacher_messages"],t["messages"])
        self.assertEqual(cot[1]["generation_mode"],"answer_conditioned")
        other=deepcopy(records[0]);other["trajectory"]["trajectory_id"]="blind-other"
        other["trajectory"]["generation_mode"]="blind"
        with self.assertRaisesRegex(ValueError,"Separate blind"):
            prepare_comparison(records+[other],observed,reviews)

    def test_customer_enums_reach_strict_http_decoding_payload(self):
        import httpx
        from agent_simulation.inference.agentic import AgenticClient
        from agent_simulation.tests.inference.test_agentic import Tokenizer
        c,t,request=self.customer();captured=[]
        def respond(req):
            captured.append(json.loads(req.content))
            return httpx.Response(200,json={"choices":[{"message":t["messages"][-1],"finish_reason":"stop"}]})
        client=AgenticClient("http://localhost/v1","test",Tokenizer(),transport=httpx.MockTransport(respond))
        try:client.complete(request,call_id="offline-enum")
        finally:client.close()
        fmt=captured[0]["response_format"]
        self.assertEqual(fmt["type"],"json_schema")
        self.assertTrue(fmt["json_schema"]["strict"])
        schema=fmt["json_schema"]["schema"]
        for stage in ("stimulus","knowledge","evaluation"):
            self.assertEqual(set(schema["properties"]["rationale"]["properties"]["evidence_refs"]["properties"][stage]["items"]["enum"]),set(reference_map(c)))

    def test_seller_prompt_schema_matches_structured_decoder(self):
        from experiments.cot_sft_pilot import decision_request
        c=seller_context()
        request=decision_request({"role":"seller","stage":"seller","context":c},"concise")
        shown=json.loads(request["messages"][0]["content"].split("Schema: ",1)[1])
        self.assertEqual(shown,request["final_schema"])
        self.assertEqual(shown["properties"]["rationale"]["properties"]["evidence"]["items"]["type"],"object")
