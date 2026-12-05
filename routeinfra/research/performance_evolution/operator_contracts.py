# SPDX-License-Identifier: Apache-2.0
"""Semantic operator contracts and factor-scoped change receipts.

The contract gate is a precondition for expensive candidate evaluation. It
binds a claimed change to an exact parent/child operator configuration,
numerical validation, measurement evidence, and acquisition costs.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Mapping


class ChangeFactor(str, Enum):
    OPERATOR_VARIANT = "operator_variant"
    INVOCATION_POLICY = "invocation_policy"
    GRAPH_RESIDENCY = "graph_residency"
    INPUT_TRANSFORM = "input_transform"


@dataclass(frozen=True)
class OperatorSpec:
    """Versioned semantics shared by interchangeable operator implementations."""

    spec_id: str
    version: str
    semantic_digest: str
    input_contract_digest: str
    output_contract_digest: str
    atol: float
    rtol: float

    def __post_init__(self) -> None:
        if not all((
            self.spec_id,
            self.version,
            self.semantic_digest,
            self.input_contract_digest,
            self.output_contract_digest,
        )):
            raise ValueError("operator spec identity and contract digests are required")
        if any(not math.isfinite(value) or value < 0 for value in (self.atol, self.rtol)):
            raise ValueError("operator tolerances must be finite and >= 0")

    @property
    def digest(self) -> str:
        return content_digest(asdict(self))


@dataclass(frozen=True)
class OperatorVariant:
    """One implementation of an OperatorSpec, identified by immutable digest."""

    variant_id: str
    spec_id: str
    spec_digest: str
    implementation_digest: str

    def __post_init__(self) -> None:
        if not all((self.variant_id, self.spec_id, self.spec_digest, self.implementation_digest)):
            raise ValueError("operator variant identity and digests are required")


@dataclass(frozen=True)
class InvocationPolicy:
    """How an operator is submitted and whether its graph is already resident."""

    mode: str
    residency: str
    graph_digest: str | None = None
    input_transform_digest: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"eager", "cuda_graph"}:
            raise ValueError("invocation mode must be 'eager' or 'cuda_graph'")
        if self.residency not in {"request_local", "resident"}:
            raise ValueError("residency must be 'request_local' or 'resident'")
        if self.mode == "eager" and self.graph_digest is not None:
            raise ValueError("eager invocation cannot bind a CUDA graph")
        if self.mode == "cuda_graph" and not self.graph_digest:
            raise ValueError("CUDA Graph invocation requires a graph digest")


@dataclass(frozen=True)
class OperatorBinding:
    """Exact operator implementation and invocation configuration."""

    spec_id: str
    spec_digest: str
    variant_id: str
    implementation_digest: str
    invocation: InvocationPolicy

    def __post_init__(self) -> None:
        if not all((
            self.spec_id,
            self.spec_digest,
            self.variant_id,
            self.implementation_digest,
        )):
            raise ValueError("operator binding identity and digests are required")

    @classmethod
    def bind(
        cls,
        spec: OperatorSpec,
        variant: OperatorVariant,
        invocation: InvocationPolicy,
    ) -> "OperatorBinding":
        return cls(
            spec_id=spec.spec_id,
            spec_digest=spec.digest,
            variant_id=variant.variant_id,
            implementation_digest=variant.implementation_digest,
            invocation=invocation,
        )

    @property
    def digest(self) -> str:
        return content_digest(asdict(self))


@dataclass(frozen=True)
class NumericalValidationReceipt:
    """Numerical result tied to one exact candidate binding and semantic spec."""

    spec_digest: str
    candidate_binding_digest: str
    candidate_artifact_digest: str
    passed: bool
    max_abs_error: float
    max_rel_error: float
    validation_digest: str

    def __post_init__(self) -> None:
        if not all((
            self.spec_digest,
            self.candidate_binding_digest,
            self.candidate_artifact_digest,
            self.validation_digest,
        )):
            raise ValueError("numerical receipt digests are required")
        if any(
            not math.isfinite(value) or value < 0
            for value in (self.max_abs_error, self.max_rel_error)
        ):
            raise ValueError("numerical errors must be finite and >= 0")


@dataclass(frozen=True)
class OperatorChangeReceipt:
    """Auditable parent→candidate change; it does not itself authorize deployment."""

    change_id: str
    parent: OperatorBinding
    candidate: OperatorBinding
    declared_factors: tuple[ChangeFactor, ...]
    numerical_validation: NumericalValidationReceipt
    measurement_receipt_digest: str
    cost_receipt_digest: str
    probe_cost_s: float
    capture_cost_s: float
    confirmation_cost_s: float
    failure_cost_s: float

    def __post_init__(self) -> None:
        if not all((
            self.change_id,
            self.measurement_receipt_digest,
            self.cost_receipt_digest,
        )):
            raise ValueError("change, measurement, and cost receipt identities are required")
        if len(set(self.declared_factors)) != len(self.declared_factors):
            raise ValueError("declared factors must be unique")
        for name in ("probe_cost_s", "capture_cost_s", "confirmation_cost_s", "failure_cost_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")

    def to_record(self) -> dict[str, object]:
        result = asdict(self)
        result["declared_factors"] = [factor.value for factor in self.declared_factors]
        result["schema"] = "routeinfra.operator-change-receipt.v1"
        return result


@dataclass(frozen=True)
class OperatorGateDecision:
    passed: bool
    rejection_codes: tuple[str, ...]
    actual_factors: tuple[ChangeFactor, ...]

    def to_record(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "rejection_codes": list(self.rejection_codes),
            "actual_factors": [factor.value for factor in self.actual_factors],
        }


def content_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)
    return f"sha256:{hashlib.sha256(payload.encode()).hexdigest()}"


def _json_default(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def changed_factors(parent: OperatorBinding, candidate: OperatorBinding) -> tuple[ChangeFactor, ...]:
    """Return the exact factor set changed between two bindings."""
    factors: list[ChangeFactor] = []
    if (
        parent.variant_id != candidate.variant_id
        or parent.implementation_digest != candidate.implementation_digest
    ):
        factors.append(ChangeFactor.OPERATOR_VARIANT)
    if parent.invocation.mode != candidate.invocation.mode:
        factors.append(ChangeFactor.INVOCATION_POLICY)
    if (
        parent.invocation.residency != candidate.invocation.residency
        or parent.invocation.graph_digest != candidate.invocation.graph_digest
    ):
        factors.append(ChangeFactor.GRAPH_RESIDENCY)
    if parent.invocation.input_transform_digest != candidate.invocation.input_transform_digest:
        factors.append(ChangeFactor.INPUT_TRANSFORM)
    return tuple(factors)


def validate_operator_change(
    receipt: OperatorChangeReceipt,
    spec: OperatorSpec,
    *,
    candidate_artifact_digest: str | None = None,
) -> OperatorGateDecision:
    """Fail closed unless the declared change exactly matches validated evidence."""
    rejects: list[str] = []
    actual = changed_factors(receipt.parent, receipt.candidate)
    if receipt.parent.spec_id != spec.spec_id or receipt.candidate.spec_id != spec.spec_id:
        rejects.append("OPERATOR_SPEC_ID_MISMATCH")
    if (
        receipt.parent.spec_digest != spec.digest
        or receipt.candidate.spec_digest != spec.digest
    ):
        rejects.append("OPERATOR_SEMANTICS_CHANGED")
    if set(actual) != set(receipt.declared_factors):
        rejects.append("DECLARED_FACTORS_DO_NOT_MATCH_DIFF")
    validation = receipt.numerical_validation
    if validation.spec_digest != spec.digest:
        rejects.append("VALIDATION_SPEC_MISMATCH")
    if validation.candidate_binding_digest != receipt.candidate.digest:
        rejects.append("VALIDATION_BINDING_MISMATCH")
    if (
        candidate_artifact_digest is not None
        and validation.candidate_artifact_digest != candidate_artifact_digest
    ):
        rejects.append("CANDIDATE_ARTIFACT_MISMATCH")
    if not validation.passed:
        rejects.append("NUMERICAL_VALIDATION_FAILED")
    if validation.max_abs_error > spec.atol:
        rejects.append("ABSOLUTE_TOLERANCE_EXCEEDED")
    if validation.max_rel_error > spec.rtol:
        rejects.append("RELATIVE_TOLERANCE_EXCEEDED")
    if not actual:
        rejects.append("EMPTY_CHANGE")
    return OperatorGateDecision(not rejects, tuple(rejects), actual)


def make_numerical_receipt(
    *,
    spec: OperatorSpec,
    candidate: OperatorBinding,
    candidate_artifact_digest: str,
    passed: bool,
    max_abs_error: float,
    max_rel_error: float,
    validation_digest: str,
) -> NumericalValidationReceipt:
    """Construct an identity-bound validation record; caller supplies real measurements."""
    return NumericalValidationReceipt(
        spec_digest=spec.digest,
        candidate_binding_digest=candidate.digest,
        candidate_artifact_digest=candidate_artifact_digest,
        passed=passed,
        max_abs_error=max_abs_error,
        max_rel_error=max_rel_error,
        validation_digest=validation_digest,
    )


def receipt_from_mapping(value: Mapping[str, object]) -> OperatorChangeReceipt:
    """Parse and validate an untrusted JSON-shaped change receipt at the API edge."""
    def binding(raw: object) -> OperatorBinding:
        if not isinstance(raw, Mapping):
            raise ValueError("binding must be an object")
        invocation_raw = raw.get("invocation")
        if not isinstance(invocation_raw, Mapping):
            raise ValueError("invocation must be an object")
        return OperatorBinding(
            spec_id=str(raw["spec_id"]),
            spec_digest=str(raw["spec_digest"]),
            variant_id=str(raw["variant_id"]),
            implementation_digest=str(raw["implementation_digest"]),
            invocation=InvocationPolicy(
                mode=str(invocation_raw["mode"]),
                residency=str(invocation_raw["residency"]),
                graph_digest=(
                    str(invocation_raw["graph_digest"])
                    if invocation_raw.get("graph_digest") is not None else None
                ),
                input_transform_digest=(
                    str(invocation_raw["input_transform_digest"])
                    if invocation_raw.get("input_transform_digest") is not None else None
                ),
            ),
        )

    validation_raw = value.get("numerical_validation")
    if not isinstance(validation_raw, Mapping):
        raise ValueError("numerical_validation must be an object")
    validation = NumericalValidationReceipt(
        spec_digest=str(validation_raw["spec_digest"]),
        candidate_binding_digest=str(validation_raw["candidate_binding_digest"]),
        candidate_artifact_digest=str(validation_raw["candidate_artifact_digest"]),
        passed=_required_bool(validation_raw["passed"], "numerical_validation.passed"),
        max_abs_error=float(validation_raw["max_abs_error"]),
        max_rel_error=float(validation_raw["max_rel_error"]),
        validation_digest=str(validation_raw["validation_digest"]),
    )
    factors_raw = value.get("declared_factors")
    if not isinstance(factors_raw, (list, tuple)):
        raise ValueError("declared_factors must be a list")
    return OperatorChangeReceipt(
        change_id=str(value["change_id"]),
        parent=binding(value["parent"]),
        candidate=binding(value["candidate"]),
        declared_factors=tuple(ChangeFactor(item) for item in factors_raw),
        numerical_validation=validation,
        measurement_receipt_digest=str(value["measurement_receipt_digest"]),
        cost_receipt_digest=str(value["cost_receipt_digest"]),
        probe_cost_s=float(value["probe_cost_s"]),
        capture_cost_s=float(value["capture_cost_s"]),
        confirmation_cost_s=float(value["confirmation_cost_s"]),
        failure_cost_s=float(value["failure_cost_s"]),
    )


def _required_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value
