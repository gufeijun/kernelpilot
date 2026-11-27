"""Generate Python rule lookups and runtime launchers."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

_HASH_THRESHOLD = 4


@dataclass
class PythonDispatch:
    lookup: Callable
    body: list[str]
    namespace: dict


def _compile_function(name, parameters, lines, namespace):
    source = f"def {name}({parameters}):\n" + "\n".join(f"    {line}" for line in lines)
    exec(compile(source, "<kpilot-dispatch>", "exec"), namespace)
    return namespace[name]


def _render(body, invoke=""):
    """Render a shared selection body to return or invoke the selected launcher."""
    return [line.replace("{invoke}", invoke) for line in body]


def _branch_source(names, entries, exact, ranges):
    lines = []
    for rules, index in entries:
        launcher = f"_launcher{index}"
        conditions = [f"v{i} == {rules[names[i]].value}" for i in exact]
        for i in ranges:
            rule = rules[names[i]]
            lower = rule.lower + rule.lower_exclusive
            upper = rule.upper - rule.upper_exclusive
            conditions.append(f"{lower} <= v{i} <= {upper}")
        if conditions:
            lines.extend((f"if {' and '.join(conditions)}:", f"    return {launcher}{{invoke}}"))
        else:
            lines.append(f"return {launcher}{{invoke}}")
            break
    return lines


def _table_source(names, group_id, buckets, exact, ranges, namespace):
    arguments = ", ".join(f"v{i}" for i in range(len(names)))
    lines = []
    table = {}
    for bucket_id, (key, candidates) in enumerate(buckets.items()):
        key = key[0] if len(exact) == 1 else key
        if not ranges:
            table[key] = namespace[f"_launcher{candidates[0][1]}"]
            continue
        fn_name = f"_bucket{group_id}_{bucket_id}"
        bucket_lines = _render(_branch_source(names, candidates, (), ranges)) + ["return None"]
        table[key] = _compile_function(fn_name, arguments, bucket_lines, namespace)
    table_name = f"_table{group_id}"
    namespace[table_name] = table
    key = f"v{exact[0]}" if len(exact) == 1 else f"({', '.join(f'v{i}' for i in exact)})"
    lines.extend((f"selected = {table_name}.get({key})", "if selected is not None:"))
    if ranges:
        lines.extend(
            (
                f"    selected = selected({arguments})",
                "    if selected is not None:",
                "        return selected{invoke}",
            )
        )
    else:
        lines.append("    return selected{invoke}")

    return lines


def compile_python_lookup(names, cases, groups):
    namespace = {f"_launcher{i}": launcher for i, (_, launcher) in enumerate(cases)}
    body = []
    for group_id, (exact, ranges, entries) in enumerate(groups):
        buckets = defaultdict(list)
        for rules, index in entries:
            key = tuple(rules[names[i]].value for i in exact)
            buckets[key].append((rules, index))
        if exact and len(buckets) >= _HASH_THRESHOLD:
            body.extend(_table_source(names, group_id, buckets, exact, ranges, namespace))
        else:
            body.extend(_branch_source(names, entries, exact, ranges))

    arguments = ", ".join(f"v{i}" for i in range(len(names)))
    lookup = _compile_function("lookup", arguments, _render(body) + ["return None"], namespace)
    return PythonDispatch(lookup, body, namespace)


def compile_python_launcher(names, generated, key_fn, bind_dispatch_args, fallback):
    count = len(names)
    variables = [f"v{i}" for i in range(count)]
    lines = ["values = _key_fn(*args, **kwargs)"]
    lines.extend((f"if len(values) != {count}:", "    _bind_dispatch_args(values)"))
    if variables:
        lines.append(f"{', '.join(variables)}, = values")
        lines.extend(
            (
                f"if {' or '.join(f'type({v}) is not int' for v in variables)}:",
                "    _bind_dispatch_args(values)",
            )
        )
    lines.extend(_render(generated.body, "(*args, **kwargs)"))
    lines.append("return _fallback(_bind_dispatch_args(values))(*args, **kwargs)")
    namespace = dict(
        generated.namespace,
        _key_fn=key_fn,
        _bind_dispatch_args=bind_dispatch_args,
        _fallback=fallback,
    )
    return _compile_function("dispatch", "*args, **kwargs", lines, namespace)
