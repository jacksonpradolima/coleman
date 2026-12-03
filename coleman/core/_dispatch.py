"""Private shallow function metadata for trusted stock-dispatch guards."""

from __future__ import annotations

from dataclasses import dataclass
from operator import is_
from types import CellType, CodeType, FunctionType
from typing import Any, cast

_EMPTY_CELL = object()


def _cell_value(cell: CellType) -> object:
    """Observe a closure cell without evaluating or copying its contents."""
    try:
        return cell.cell_contents
    except ValueError:
        return _EMPTY_CELL


@dataclass(frozen=True)
class _FunctionState:
    """Retain shallow Python dispatch metadata, never state-admission results.

    Notes
    -----
    Function code, default containers, keyword-default members and closure-cell
    contents must keep their original identities. Nested mutable defaults,
    referenced globals and arbitrary Python are not recursively frozen. Closure
    observation covers the generated frozen dataclass initializer's actual
    allocation helper without replacing that initializer's behavior.
    """

    function: FunctionType
    code: CodeType
    defaults: tuple[Any, ...] | None
    keywords: dict[str, Any] | None
    keyword_members: tuple[tuple[str, Any], ...]
    closure: tuple[CellType, ...] | None
    closure_values: tuple[object, ...]

    def unchanged(self) -> bool:
        """Refuse changed call dispatch while retaining shallow identity limits."""
        value = cast(FunctionType, self.function)
        if (
            value.__code__ is not self.code
            or value.__defaults__ is not self.defaults
            or value.__kwdefaults__ is not self.keywords
            or value.__closure__ is not self.closure
        ):
            return False
        if not self._keywords_unchanged():
            return False
        return all(
            _cell_value(cell) is original
            for cell, original in zip(self.closure or (), self.closure_values, strict=True)
        )

    def _keywords_unchanged(self) -> bool:
        """Compare shallow keyword defaults without invoking member equality."""
        if self.keywords is None:
            return True
        if dict.__len__(self.keywords) != len(self.keyword_members):
            return False
        return all(
            dict.__contains__(self.keywords, name) and dict.__getitem__(self.keywords, name) is original
            for name, original in self.keyword_members
        )


def _dispatch_functions(member: object) -> list[FunctionType]:
    """Collect stock functions and descriptor accessors without invoking them."""
    kind = type(member)
    if kind is FunctionType:
        return [cast(FunctionType, member)]
    if isinstance(member, (staticmethod, classmethod)) and kind in (staticmethod, classmethod):
        return _dispatch_functions(member.__func__)
    if isinstance(member, property) and kind is property:
        return [
            function
            for accessor in (member.fget, member.fset, member.fdel)
            for function in _dispatch_functions(accessor)
        ]
    return []


def _dispatch_snapshot(members: tuple[object, ...]) -> tuple[_FunctionState, ...]:
    """Capture immutable references to supported stock callable metadata only."""
    result = []
    for member in members:
        for function in _dispatch_functions(member):
            keywords, closure = function.__kwdefaults__, function.__closure__
            result.append(
                _FunctionState(
                    function,
                    function.__code__,
                    function.__defaults__,
                    keywords,
                    () if keywords is None else tuple(dict.items(keywords)),
                    closure,
                    tuple(_cell_value(cell) for cell in closure or ()),
                )
            )
    return tuple(result)


@dataclass(frozen=True)
class _ClassState:
    """Retain own bindings, MRO and shallow Pydantic configuration identities."""

    owner: type[Any]
    ancestry: tuple[type[Any], ...]
    members: tuple[tuple[str, Any], ...]
    configuration: dict[str, Any] | None
    configuration_members: tuple[tuple[str, Any], ...]

    @classmethod
    def capture(cls, owner: type[Any]) -> _ClassState:
        """Observe an owned class without evaluating inherited descriptors."""
        namespace = type.__getattribute__(owner, "__dict__")
        configuration = namespace.get("model_config")
        kind = type(configuration)
        configuration = configuration if kind is dict else None
        return cls(
            owner,
            type.__getattribute__(owner, "__mro__"),
            tuple(namespace.items()),
            configuration,
            () if configuration is None else tuple(dict.items(configuration)),
        )

    def unchanged(self) -> bool:
        """Check every original class binding and reject added class members."""
        current = type.__getattribute__(self.owner, "__dict__")
        ancestry = type.__getattribute__(self.owner, "__mro__")
        # Both MRO objects stay pinned here. Require identity without invoking
        # tuple equality or an element's class/metaclass comparison callback.
        return (
            is_(ancestry, self.ancestry)
            and len(current) == len(self.members)
            and all(name in current and current[name] is value for name, value in self.members)
            and self._configuration_unchanged(current.get("model_config"))
        )

    def _configuration_unchanged(self, current: Any) -> bool:
        """Compare an original own config dictionary without value equality."""
        if self.configuration is None:
            return True
        kind = type(current)
        return (
            kind is dict
            and current is self.configuration
            and dict.__len__(current) == len(self.configuration_members)
            and all(
                dict.__contains__(current, name) and dict.__getitem__(current, name) is value
                for name, value in self.configuration_members
            )
        )


@dataclass(frozen=True)
class _NamespaceState:
    """Retain shallow owning-module dispatch metadata without admitted data.

    Notes
    -----
    Original module bindings retain their identities; names added later are
    ignored. Owned classes retain their complete namespaces and MRO identities.
    An original own ``model_config`` dictionary also retains its shallow
    members. No configuration is inferred from inherited descriptors.
    Functions retain the existing shallow code/default/closure profile. This
    stores no input, state, digest, admission result or validation certificate.
    """

    namespace: dict[str, Any]
    members: tuple[tuple[str, Any], ...]
    classes: tuple[_ClassState, ...]
    functions: tuple[_FunctionState, ...]

    def unchanged(self) -> bool:
        """Observe current binding identities without invoking value equality."""
        return (
            all(
                dict.__contains__(self.namespace, name) and dict.__getitem__(self.namespace, name) is value
                for name, value in self.members
            )
            and all(owner.unchanged() for owner in self.classes)
            and all(function.unchanged() for function in self.functions)
        )


def _namespace_snapshot(namespace: dict[str, Any]) -> _NamespaceState:
    """Capture original owning-module bindings and shallow callable dispatch.

    Parameters
    ----------
    namespace : dict of str to object
        Actual owning module's globals, captured after its definitions and before
        consumer customization. The live dictionary is retained for comparison.

    Returns
    -------
    _NamespaceState
        Frozen comparison metadata for original bindings, complete own-class
        namespaces/MROs, shallow own Pydantic configurations and module/member
        function code/default/closure state.

    Notes
    -----
    An owned class declares this module's exact ``__name__`` as its
    ``__module__``. Imported classes are not traversed. Later new module names
    are ignored; deleted or rebound original names and added class members
    reject. Mutable values are not deeply frozen. No domain input, identity,
    cache, I/O, reader result or admission authority is captured.
    """
    members = tuple(dict.items(namespace))
    module_name = dict.get(namespace, "__name__")
    classes = tuple(
        _ClassState.capture(value)
        for _name, value in members
        if isinstance(value, type) and type.__getattribute__(value, "__module__") == module_name
    )
    functions = _dispatch_snapshot(
        tuple(value for _name, value in members) + tuple(value for owner in classes for _name, value in owner.members)
    )
    return _NamespaceState(namespace, members, classes, functions)
