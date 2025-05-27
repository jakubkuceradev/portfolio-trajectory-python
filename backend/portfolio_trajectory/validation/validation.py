"""Support for simple validation for classes that do not need to be Pydantic models."""

import numpy as np


def validate_type(name, obj, expected_type):
    """Validates if a provided object is of the expected type."""
    if not isinstance(obj, expected_type):
        raise TypeError(
            f"Expected '{name}' type {type(obj).__name__} to be {expected_type.__name__}"
        )


def validate_two_lengths(name_a, obj_a, name_b, obj_b):
    """Validates if two objects have the same length."""
    if len(obj_a) != len(obj_b):
        raise ValueError(
            f"Expected '{name_a}' length {len(obj_a)} to match '{name_b}' length {len(obj_b)}"
        )


def validate_two_ndarray_shapes(name_a, array_a, name_b, array_b):
    """Validates if two numpy.ndarray objects have the same shape."""
    validate_type(name_a, array_a, np.ndarray)
    validate_type(name_b, array_b, np.ndarray)
    if array_a.shape != array_b.shape:
        raise ValueError(
            f"Expected '{name_a}' shape {array_a.shape} to match '{name_b}' shape {array_b.shape}"
        )


def validate_attribute_type(obj, attribute_name, expected_type):
    """Validates if a specified attribute of an object is of the expected type."""
    attribute = getattr(obj, attribute_name)
    validate_type(attribute_name, attribute, expected_type)


def validate_two_attribute_lengths(obj, name_a, name_b):
    """Validates if two attributes of an object are of the same length."""
    attribute_a = getattr(obj, name_a)
    attribute_b = getattr(obj, name_b)
    validate_two_lengths(name_a, attribute_a, name_b, attribute_b)


def validate_two_attribute_shapes(obj, name_a, name_b):
    """Validates if two attributes of an object are of the same shape."""
    attribute_a = getattr(obj, name_a)
    attribute_b = getattr(obj, name_b)
    validate_two_ndarray_shapes(name_a, attribute_a, name_b, attribute_b)


def validate_attribute_types(obj, expected_type_dict: dict[str, type]):
    """Validates if attributes of an object are of the expected types."""
    for name, expected_type in expected_type_dict.items():
        validate_attribute_type(obj, name, expected_type)


def validate_attribute_lengths(obj, attributes: list[str]):
    """Validates if attributes of an object are of the same lengths."""
    for name in attributes[1:]:
        validate_two_attribute_lengths(obj, name, attributes[0])


def validate_attribute_shapes(obj, attributes: list[str]):
    """Validates if attributes of an object are of the same shapes."""
    for name in attributes[1:]:
        validate_two_attribute_shapes(obj, name, attributes[0])
