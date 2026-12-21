# Explicit submission comparison

Use the same seeded ten tasks and eleven harnesses for each condition. The before condition uses the pilot with the original finish rules. The after condition enables `ELT_PILOT_EXPLICIT_FINISH=1` in each pilot subprocess. Both conditions disable automatic summarization, retain native pruning and use the original scoring function. The comparison has 110 combinations per condition and one repeat per combination.

## Added submission actions

| Harness | Before | After |
|---|---|---|
| claude | The SDK can end a conversation after a reply | Added `submit` |
| deep-agents | The agent can finish with a text reply | Added `submit` |
| minimax-code | The SDK reports the run outcome | Added `submit` |
| opencode | The CLI can end a run with a reply | Added `submit` |
| pi | The SDK can return a stop after a reply | Added `submit` |

The provider bridge adds this function to the rendered tool list. The raw incoming client request is logged before the addition. The normalized prompt, tool menu and `finish_policy` event record the actual interface seen by the model. A sole `submit` call accepts a JSON object with an optional string `message`. It hands the current workspace to the normal grader immediately. A malformed argument or an attempt to submit alongside another tool does not count as submission.

## Retained native submission actions

| Harness | Native action | Completion evidence |
|---|---|---|
| codex | `submit` | Successful SDK worker receipt |
| codex-cli | `exec_command` with exactly `/tmp/elt-submit` | Matching command call ID and successful CLI exit header, or native submission receipt |
| mini-swe | `bash` with `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` | The native worker reports `Submitted` |
| openhands | `finish` | Successful SDK worker receipt |
| spider | `Action: Terminate(output="...")` | Native text-action parser and finished worker receipt |
| swe | `submit` | Native submitted exit status |

## What changes on a planning turn

1. A clean reply without an action consumes one of the original 100 model turns. A planning response does not submit the task. Spider's textual actions are dispatched to its native parser.
2. The bridge keeps the worker request open. The next sample receives the visible reply text, if any, and a continuation message. No logged thinking fields, private reasoning or synthetic tool results are inserted. Held replies have sampler events and a planning event. They do not produce a fabricated worker response.
3. Later worker requests retain the native harness history. Planning text from a held response is available during that continuation, then the worker controls its next history. The full observable trace remains on disk.
4. Successful submission ends sampling. The workspace and the original scoring process determine reward. An explicit submission can still fail evaluation. Existing time, context, model, malformed output and runtime limits can still end the attempt. A worker exit without a submission receipt is labeled separately.
5. Compare the two conditions by identical harness and task. Report gains and losses, per-run reward, planning turns, tokens, truncation and failures. This intervention changes both the instructions and completion behavior. It does not isolate the effect of summarization. Sampling is stochastic, with one observation per task and harness per condition.

The output paths and source revisions for the two conditions are recorded in the comparison manifest. The score denominator includes operational failures. Mean numeric reward uses only available grades. Any infrastructure retry is retained separately with the original evidence.

## Paired run locations

1. Keep all original-condition files under `results/harness-tax-wosum/pilot/` with the original launcher revision.
2. Start the explicit-submission condition with the updated launcher and its own `pilot/after/` matrix, lock, audit and status. Match the frozen task selection hash, order and model. Keep the before results intact.
3. Join by harness and task ID under `pilot/comparison/`. Treat phase order, storage placement during preflight, runtime load, censoring and model sampling as sources of uncertainty.
