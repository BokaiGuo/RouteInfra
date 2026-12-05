# Operator change contracts and evidence gates

RouteInfra models a kernel/engine choice as a constrained change, not merely
as three independent configuration fields.

## Domain objects

- `OperatorSpec` defines versioned semantics: semantic identity, input/output
  contracts, and numerical tolerances.
- `OperatorVariant` identifies one implementation and binds it to exactly one
  `OperatorSpec`.
- `InvocationPolicy` records eager versus CUDA Graph execution, graph
  residency, graph identity, and any input-transform identity.
- `OperatorBinding` is one exact variant/policy combination.
- `OperatorChangeReceipt` binds parent and candidate configurations, the
  factors claimed to have changed, numerical-validation evidence, measurement
  and cost receipt identities, and probe/capture/confirmation/failure costs.

For example, changing Flash to cuDNN while staying eager should declare only
`operator_variant`. Changing eager to CUDA Graph while retaining Flash should
declare `invocation_policy`; a newly captured graph also changes graph
residency/identity and must be recorded as such. If a backend change also
requires an input transform or graph rebuild, the receipt declares that
combined action and records its costs instead of attributing all benefit to
the backend.

## Gate behavior

`EvaluationFunnel` accepts an optional `operator_spec`. Candidates carrying
an operator change receipt are checked before build, symbolic, or hardware
evaluation. The gate fails closed when:

- parent/candidate semantics do not match the registered spec;
- declared factors differ from the actual parent→candidate configuration diff;
- numerical validation refers to another semantic spec, binding, or candidate
  artifact;
- the reported numerical result fails or exceeds either declared tolerance;
- no factor actually changed.

The exact change receipt and gate decision are included in the immutable
evaluation receipt digest and diagnostic card. A rejected change starts no
expensive funnel stages. Candidates without an operator-change receipt retain
the existing evaluation behavior.

## Evidence boundary

The contract gate checks identity, factor attribution, and reported validation
results. It is not a numerical validator and does not prove semantic
equivalence. The configured correctness stage must execute the candidate
against the actual test suite; a trusted adapter must generate the validation
receipt from that run. Likewise, the measurement and cost digests must resolve
to trusted receipts in the surrounding store. A digest-shaped string alone is
not proof of execution or provenance.

The performance archive should retain negative receipts with their context
and factor scope. They can inform which probe to buy next, but cannot authorize
a switch in a different invocation policy, shape family, dtype, or device.

## Current scope

This contract is now part of the performance-evolution Candidate and
EvaluationFunnel APIs. The CUDA attention value audit remains a post-hoc
exploration and does not demonstrate that a factor-first chooser improves
search. The next causal experiment still needs matched flat/factor-first
decision arms with identical candidate labels, history, model/token budget,
probe budget, and a fresh independent holdout.
