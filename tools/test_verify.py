import io
import json
import time
import unittest
from email.message import Message
from unittest.mock import Mock, patch

from tools.verify import (
    BASE_CONTEXT_PER_SLOT,
    PROJECTOR,
    VerificationError,
    inspect_engine,
    read_stream,
    score,
    stats,
    vision_smoke,
    vision_tool_roundtrip,
)


class FakeResponse(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = Message()
        self.headers["Content-Type"] = "text/event-stream"


class VerifyTests(unittest.TestCase):
    def test_stream_uses_engine_usage_and_requires_done(self):
        events = (
            b'data: {"choices":[{"delta":{"content":"some text"}}]}\n\n'
            b'data: {"choices":[{"finish_reason":"length"}]}\n\n'
            b'data: {"choices":[],"usage":{"completion_tokens":23,"prompt_tokens":512}}\n\n'
        )
        content = []
        finish, ttft, usage = read_stream(
            FakeResponse(events + b"data: [DONE]\n\n"), time.monotonic(), content
        )
        self.assertEqual(content, ["some text"])
        self.assertEqual(finish, "length")
        self.assertEqual(usage["completion_tokens"], 23)
        self.assertGreaterEqual(ttft, 0)
        with self.assertRaisesRegex(VerificationError, "incomplete"):
            read_stream(FakeResponse(events), time.monotonic())

    def test_overlapping_requests_are_measured_by_wall_clock(self):
        data = [
            {
                "start": 1.0,
                "end": 5.0,
                "completion_tokens": 90,
                "ttft_s": 1.0,
                "latency_s": 4.0,
            },
            {
                "start": 2.0,
                "end": 6.0,
                "completion_tokens": 110,
                "ttft_s": 2.0,
                "latency_s": 4.0,
            },
        ]
        self.assertEqual(stats(data)["output_tps"], 40.0)
        self.assertEqual(stats(data)["p95_ttft_s"], 2.0)

    def test_primary_score_is_mean_of_workload_medians(self):
        groups = []
        for concurrency in (1, 2):
            for target in (512, 1536):
                for offset in (0, 5, 100):
                    groups.append(
                        {
                            "concurrency": concurrency,
                            "input_target": target,
                            "output_tps": concurrency * target / 128 + offset,
                            "requests": [{"ttft_s": 0.5}],
                        }
                    )
        totals = score(groups)
        self.assertEqual(totals["score_output_tps"], 21.0)
        self.assertEqual(totals["concurrency_1_output_tps"], 13.0)

    def test_log_gate_rejects_reduced_context_cpu_fallback_and_oom(self):
        good = (
            f"srv init: initializing, n_slots = 2, n_ctx_slot = {BASE_CONTEXT_PER_SLOT}, kv_unified = 'false'\n"
            "load_tensors: offloaded 40/41 layers to GPU\n"
            "load_tensors: CUDA0 model buffer size = 15000.00 MiB\n"
            "llama_context: CUDA0 compute buffer size = 435.15 MiB\n"
            f"srv load_model: loaded multimodal model, '/models/.vision/{PROJECTOR}'\n"
        )
        self.assertEqual(inspect_engine(good, 2)["offloaded_layers"], 40)
        for bad in (
            good.replace(f"n_ctx_slot = {BASE_CONTEXT_PER_SLOT}", "n_ctx_slot = 1024"),
            good + "cap image_max_tokens (original=1024) to 256 (n_ubatch = 512)",
            good.replace("CUDA0", "CPU"),
            good.replace(PROJECTOR, "unlocked.gguf"),
            good + "CUDA error: out of memory",
        ):
            with self.assertRaises(VerificationError):
                inspect_engine(bad, 2)

    def test_vision_smoke_requires_image_dependent_answers(self):
        seen = []

        def respond(_api, parts, *, maximum, stream, content):
            seen.append(parts)
            content.append("Blue." if stream else "Red.")
            return {"latency_s": 0.2}

        with patch("tools.verify.request_chat", side_effect=respond):
            report = vision_smoke(None)
        self.assertEqual(seen[0][0], seen[1][0])
        self.assertNotEqual(
            seen[0][1]["image_url"]["url"], seen[1][1]["image_url"]["url"]
        )
        self.assertEqual([x["expected_color"] for x in report], ["red", "blue"])
        self.assertEqual([x["stream"] for x in report], [False, True])

        def same_answer(_api, _parts, *, maximum, stream, content):
            content.append("Red.")
            return {"latency_s": 0.2}

        with (
            patch("tools.verify.request_chat", side_effect=same_answer),
            self.assertRaisesRegex(VerificationError, "blue image"),
        ):
            vision_smoke(None)

    def test_vision_tool_roundtrip_checks_image_result_and_preserves_call_id(self):
        def response(choice):
            return io.BytesIO(json.dumps({"choices": [choice]}).encode())

        function = {"name": "record_image_side", "arguments": '{"side":"right"}'}
        call = {"id": "call_img", "type": "function", "function": function}
        first = {"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}
        api = Mock()
        api.open.side_effect = [
            response(first),
            response({"message": {"content": "Right."}}),
        ]
        self.assertEqual(vision_tool_roundtrip(api)["side"], "right")
        first_request = api.open.call_args_list[0].args[1]
        second_request = api.open.call_args_list[1].args[1]
        self.assertEqual(
            first_request["tool_choice"]["function"]["name"], "record_image_side"
        )
        self.assertEqual(second_request["messages"][0], first_request["messages"][0])
        self.assertEqual(second_request["messages"][1]["tool_calls"], [call])
        self.assertEqual(second_request["messages"][2]["tool_call_id"], "call_img")
        self.assertEqual(second_request["tool_choice"], "none")

        function["arguments"] = '{"side":"left"}'
        api.open.side_effect = [response(first)]
        with self.assertRaisesRegex(VerificationError, "did not identify the red half"):
            vision_tool_roundtrip(api)


if __name__ == "__main__":
    unittest.main()
