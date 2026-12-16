# Social experiment request journal

`harness/interaction_log.py` provides a small reusable recording boundary for
agent interaction experiments. `selves/negotiation/` is its first consumer.

Supply an output directory, serializable configuration, explicit source files,
and a `call(prompt, seed)` function returning text and usage metadata. Each `ask`
also records the caller's identity fields (agent, round, stage, etc.). Responses,
including truncated or failed calls, are saved before being parsed by the scenario.
The journal does not interpret messages, choose actions, or adjudicate outcomes.

Resume recomputes the request and checks it against the saved prompt, seed and
identity. The consumer is responsible for constructing observations that respect
privacy and for releasing messages only after an exchange is complete. It must
also check for unexpected trailing records and close the journal lock.

Source snapshots and hashes prevent accidental resume under changed logic. Call
usage is aggregated from recorded metadata; missing measurements remain null.
The log supports exact replay of recorded responses, not a guarantee of identical
model regeneration. Interrupted partial JSON lines fail explicitly; an in-flight
call that was never recorded may be repeated after a process crash.
