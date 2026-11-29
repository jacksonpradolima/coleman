"""Pure shared JSON, identity and legacy finite-number primitives.

Existing imports remain aliases of these objects. COLEMAN JSON v1 preserves
signed binary64 zero and is not cross-language RFC 8785 canonical JSON.
"""

from __future__ import annotations

import hashlib
import json
import json.decoder as json_decoder
import json.encoder as json_encoder
import math
from decimal import Decimal
from typing import Annotated, Any

from pydantic import Field

from coleman.core._dispatch import _namespace_snapshot

MAX_MEMBERS = 4096
MAX_DIMENSIONS = 64

Identifier = Annotated[str, Field(strict=True, min_length=1, pattern=r"^\S+(?:[^\r\n]*\S)?$")]
Fingerprint = Annotated[str, Field(strict=True, pattern=r"^sha256:[0-9a-f]{64}$")]
# Preserve legacy Pydantic finite-float coercion; new math uses numeric.Binary64.
Finite = Annotated[float, Field(strict=True, allow_inf_nan=False)]


def canonical_json(payload: Any) -> str:
    """Encode JSON values deterministically with finite numbers only.

    Parameters
    ----------
    payload : object
        JSON values: string-keyed dictionaries, lists, strings, booleans,
        integers, finite floats or null. Array order remains significant.

    Returns
    -------
    str
        Compact JSON with sorted keys and unescaped UTF-8 text.

    Raises
    ------
    ValueError
        If an object key is not a string or a float is non-finite.
    TypeError
        If an input contains a non-JSON Python object.

    Notes
    -----
    Performs no filesystem access, rounding or ``default=str`` coercion.
    This is COLEMAN JSON v1, not RFC 8785 cross-language JCS. The caller must
    bound payload size/depth before using untrusted data. Plain built-in trees
    are validated before one complete encoding. Subclasses, large integers,
    non-finite values and deeper trees retain the original recursive encoder;
    the fast-path routing depth is not a new acceptance limit.
    """
    if not _plain_json_tree(payload):
        return _legacy_canonical_json(payload)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _plain_json_tree(payload: Any, remaining: int = 64) -> bool:  # pylint: disable=too-many-return-statements
    """Select hook-free built-ins without rejecting or normalizing other input.

    Parameters
    ----------
    payload : object
        Original value; no subclass hook or conversion is invoked here.
    remaining : int, optional
        Remaining container budget for this routing pass, default 64. Exhaustion
        selects the original encoder rather than imposing an acceptance limit.

    Returns
    -------
    bool
        Whether one final standard encoding can handle the plain tree. Integers
        above 2048 bits use the original routine, including its digit-limit and
        error-order behavior, even when that integer would encode successfully.

    Notes
    -----
    Exact type checks avoid invoking user container, comparison or conversion
    hooks during this preflight. A false result sends the entire original root
    to the legacy routine, preserving its error order and subtype callbacks.
    The routing budget avoids traversing deep/cyclic inputs before that routine.
    Scalars are checked before container introspection. Arrays are scanned in
    their original order without a generator or copied sibling collection;
    recursive storage is O(depth), and every alias occurrence is checked anew.
    """
    payload_type = type(payload)
    if payload_type is str or payload is None or payload_type is bool:
        return True
    if payload_type is int:
        return int.bit_length(payload) <= 2048
    if payload_type is float:
        return math.isfinite(payload)
    if payload_type is dict:
        return remaining > 0 and _plain_json_object(payload, remaining - 1)
    if payload_type is list:
        if remaining <= 0:
            return False
        return _plain_json_array(payload, remaining - 1)
    return False


# Keep each first-failure return before any later value or subclass is inspected.
def _plain_json_object(payload: dict[Any, Any], remaining: int) -> bool:
    """Inspect each exact key and value in their original insertion order.

    Parameters
    ----------
    payload : dict
        Already identified built-in dictionary, never a user-defined mapping.
    remaining : int
        Routing budget for its values; it does not reject the original root.

    Returns
    -------
    bool
        False at the first nonplain key/value so original encoding can decide
        which error or subtype hook precedes later siblings.

    Notes
    -----
    Exact leaf checks stay in this loop to avoid a routing call per scalar.
    Nested containers use the shared routing tail with the already read type.
    Each repeated alias runs in insertion order and consumes its own allowance.
    """
    for key, value in payload.items():
        if type(key) is not str:  # pylint: disable=unidiomatic-typecheck
            return False
        value_type = type(value)
        if value_type is str or value is None or value_type is bool:
            continue
        if value_type is int:
            accepted = int.bit_length(value) <= 2048
        elif value_type is float:
            accepted = math.isfinite(value)
        else:
            accepted = _plain_json_nested(value, value_type, remaining)
        if not accepted:
            return False
    return True


def _plain_json_array(payload: list[Any], remaining: int) -> bool:
    """Inspect exact array elements without per-scalar recursion or copies.

    Parameters
    ----------
    payload : list
        Already selected exact built-in array, never a subclass or iterator.
    remaining : int
        Container allowance for each child. Scalar leaves consume no depth;
        exhaustion selects whole-root legacy encoding rather than rejection.

    Returns
    -------
    bool
        Whether all occurrences are plain finite JSON under the routing budget.
        A false result leaves the original encoder's errors/hooks authoritative.

    Notes
    -----
    Checks retain original array order, the 2048-bit integer fallback and every
    alias occurrence. Only containers recurse, so storage is O(depth). The
    matching object loop deliberately inlines the same cheap checks; no value
    is coerced, cached or materialized into a second sibling collection.
    """
    for value in payload:
        value_type = type(value)
        if value_type is str or value is None or value_type is bool:
            continue
        if value_type is int:
            accepted = int.bit_length(value) <= 2048
        elif value_type is float:
            accepted = math.isfinite(value)
        else:
            accepted = _plain_json_nested(value, value_type, remaining)
        if not accepted:
            return False
    return True


def _plain_json_nested(value: Any, value_type: type[Any], remaining: int) -> bool:
    """Route an already classified nonscalar without reexamining siblings.

    Parameters
    ----------
    value : object
        Original child, whose scalar cases the caller has already handled.
    value_type : type
        Its previously observed exact type; subclasses are never normalized.
    remaining : int
        Remaining container allowance, with the existing whole-root fallback.

    Returns
    -------
    bool
        The original recursive route for an exact container, otherwise false.

    Notes
    -----
    Performs no conversion, caching or scalar inspection. Recursive results
    retain their original single truth observation in the calling loop.
    """
    if value_type is dict:
        return remaining > 0 and _plain_json_object(value, remaining - 1)
    if value_type is list:
        if remaining <= 0:
            return False
        return _plain_json_array(value, remaining - 1)
    return False


def _legacy_canonical_json(payload: Any) -> str:
    """Retain the original recursive encoding, subtype hooks and error order.

    Parameters
    ----------
    payload : object
        Entire original root, including uncommon integer values or subclasses.

    Returns
    -------
    str
        Original COLEMAN JSON v1 text, with unchanged standard encoder options.

    Raises
    ------
    ValueError, TypeError
        Original invalid key, value, numeric or standard encoding failures.
    RecursionError
        Cyclic or excessively deep recursion under the original runtime policy.

    Notes
    -----
    Subtype callbacks propagate their own failures. Keeping self-recursion in
    this routine preserves their order before later sibling values are visited.
    """
    if isinstance(payload, dict):
        for key, value in payload.items():
            if not isinstance(key, str):
                raise ValueError("Canonical JSON object keys must be strings")
            _legacy_canonical_json(value)
    elif isinstance(payload, list):
        for value in payload:
            _legacy_canonical_json(value)
    elif payload is not None and not isinstance(payload, str | bool | int | float):
        raise TypeError("Canonical input must contain only JSON values")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def decode_json(payload: str | bytes, *, exact_decimals: bool = False) -> Any:
    """Parse JSON while rejecting duplicate object keys at every depth.

    Parameters
    ----------
    payload : str or bytes
        Complete JSON document. Callers must impose their own byte/depth limits.
    exact_decimals : bool, optional
        Preserve non-integral numeric literals as ``decimal.Decimal`` until
        typed validation. The default retains the legacy binary64 parser.

    Returns
    -------
    object
        Decoded JSON value; no domain/schema validation is performed here.

    Raises
    ------
    ValueError
        If syntax or duplicate keys make the document invalid.
    UnicodeDecodeError
        If input bytes cannot be decoded by the standard JSON reader.

    Notes
    -----
    Accesses no files. Non-standard numeric constants and contract-specific
    finite-number, shape and version constraints must be rejected by the
    consuming typed contract; this helper is not their replacement.
    """

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Reject ambiguous duplicate keys at every object depth."""
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(payload, object_pairs_hook=unique_object, parse_float=Decimal if exact_decimals else float)


def fingerprint(payload: Any) -> str:
    """Hash canonical JSON input with an identified SHA-256 digest.

    Parameters
    ----------
    payload : object
        JSON-compatible input accepted by ``canonical_json``.

    Returns
    -------
    str
        ``sha256:`` followed by 64 lowercase hexadecimal characters.

    Raises
    ------
    ValueError
        If canonical encoding rejects a key or non-finite value.
    TypeError
        If the input contains a non-JSON object.

    Notes
    -----
    Performs no filesystem access. Hashes content rather than authenticating
    its producer, license, temporal availability or scientific eligibility.
    """
    return "sha256:" + hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


# Standard-library dispatch is assumed stock at first COLEMAN import.
_JSON_LIBRARY_DISPATCHES = tuple(_namespace_snapshot(vars(module)) for module in (json, json_encoder, json_decoder))

# Owning-module metadata precedes downstream consumer customization.
_ORIGINAL_DISPATCH = _namespace_snapshot(globals())
