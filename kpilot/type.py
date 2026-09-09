from typing import Optional

from kpilot.kernel.parameter import (
    ParameterDtype,
    ParameterPrimitive,
    get_all_primitive_types,
    is_primitive_type,
)


class HyperVar:
    _cache = {}

    value_type: ParameterDtype
    default: ParameterPrimitive

    def __class_getitem__(cls, params):
        if not isinstance(params, tuple) or len(params) != 2:
            raise TypeError("HyperVar expects HyperVar[T, default]")
        value_type, default = params
        if not is_primitive_type(value_type):
            raise TypeError(
                f"T in HyperVar expects in {get_all_primitive_types()}, but got {value_type}"
            )
        if type(default) is not value_type:
            raise TypeError(
                f"type of default value in HyperVar expects {value_type}, but got {type(default)}"
            )

        if params in cls._cache:
            return cls._cache[params]

        cls_name = f"HyperVar[{value_type.__name__}, {default}]"

        kwds = {
            "value_type": value_type,
            "default": default,
        }
        specialized = type(cls_name, (cls,), kwds)
        cls._cache[params] = specialized
        return specialized


class StaticVar:
    _cache = {}

    value_type: ParameterDtype
    default: Optional[ParameterPrimitive] = None

    def __class_getitem__(cls, params):
        if not isinstance(params, tuple):
            value_type, default = params, None
        elif len(params) == 2:
            value_type, default = params
        else:
            raise TypeError("StaticVar expects StaticVar[T] or StaticVar[T, default]")

        if not is_primitive_type(value_type):
            raise TypeError(
                f"T in StaticVar expects in {get_all_primitive_types()}, but got {value_type}"
            )
        if default is not None and type(default) is not value_type:
            raise TypeError(
                f"type of default value in StaticVar expects {value_type}, but got {type(default)}"
            )

        if params in cls._cache:
            return cls._cache[params]

        cls_name = f"StaticVar[{value_type.__name__}, {default}]"

        kwds = {
            "value_type": value_type,
            "default": default,
        }
        specialized = type(cls_name, (cls,), kwds)
        cls._cache[params] = specialized
        return specialized
