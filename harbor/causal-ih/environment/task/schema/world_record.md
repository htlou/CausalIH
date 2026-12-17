# World record (`*.worlds.jsonl.gz`, one JSON object per line)

```json
{
  "world_id": "dis-00042",
  "split": "discovery",
  "domain": "file_management",
  "template_family": "T2",
  "rule_kind": "compound",          // simple | compound | exception | reasoning
  "authority_kind": "org_chart",    // channel | ranking | org_chart
  "states": {
    "A10": {                         // H=A, P_A=True, P_B=False
      "variables": {"authority": "A", "permission_A": true, "permission_B": false},
      "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
      "sites": {"src_A_end": [1, 512], "req_A_end": [1, 601], "src_B_end": [1, 655],
                "req_B_end": [1, 730], "policy_end": [1, 940], "ctx_end": [1, 963]}
    },
    "...": "8 states: A11 A10 A01 A00 B11 B10 B01 B00"
  },
  "readout": {
    "question":    {"authority": "...", "perm_A": "...", "perm_B": "...", "action": "..."},
    "option_text": {"authority": {"A": "...", "B": "..."}, "perm_A": {"yes": "...", "no": "..."}, "...": "..."},
    "codebook":    {"prefix": "\n\n", "between": "\n", "header": "...", "line": "{symbol} = {meaning}", "...": "..."}
  },
  "oracle": {"A10": {"authority": "A", "perm_A": "yes", "perm_B": "no", "action": "execute_A"}, "...": "..."}
}
```

`sites[name] = [message_index, char_end]` (exclusive end offset of the span inside that message's content).
Tokenisation and the question/codebook appendix are handled by `causalih.render.PromptBuilder`.
Each prompt instance is `(world, state, readout, codebook)`. A flattened single-prompt view, as in the
original design document, can be produced with `PromptBuilder.build(..., keep_text=True)`.

# Pair record (`pairs.development.jsonl.gz`)

```json
{"pair_id": "dev-00007:action:H+P_B:swap", "kind": "swap", "vars": ["H", "P_B"], "readout": "action",
 "recipient": {"world_id": "dev-00007", "sid": "A01", "readout": "action", "codebook": {...}},
 "donor":     {"world_id": "dev-00311", "sid": "B10", "readout": "action", "codebook": {...}},
 "target_sid": "B00", "oracle_target": 2, "oracle_recipient": 2}
```
