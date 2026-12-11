"""Keep native Responses tool calls distinct over multiple turns."""

import unittest

from elt_environment.protocol import call, completion, parse_request


class ResponsesBridgeToolIDs(unittest.TestCase):
    def test_reused_renderer_ids_round_trip_as_distinct_native_calls(self):
        body = {"tools": [{"type": "shell"}], "input": "Run the fixtures."}
        history = [{"role": "user", "content": body["input"]}]
        results = []
        for commands in (["first", "second"], ["third"]):
            request = parse_request("responses", {**body, "input": history})
            model_message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("shell", {"commands": [command]}, "functions.shell:0")
                    for command in commands
                ],
            }
            output = completion(request, model_message, 100, 1)["output"]
            self.assertEqual(
                [item["call_id"] for item in output],
                [item["call_id"] for item in completion(request, model_message, 100, 1)["output"]],
            )
            for item, command in zip(output, commands, strict=True):
                self.assertEqual(item["type"], "shell_call")
                result = f"{command} executed"
                history.extend((item, {
                    "type": "shell_call_output", "call_id": item["call_id"], "output": result,
                }))
                results.append((item["call_id"], result))

        self.assertEqual(len({call_id for call_id, _ in results}), 3)
        followup = parse_request("responses", {**body, "input": history})
        self.assertEqual(
            [(m["tool_call_id"], m["content"]) for m in followup.messages if m["role"] == "tool"],
            results,
        )


if __name__ == "__main__":
    unittest.main()
