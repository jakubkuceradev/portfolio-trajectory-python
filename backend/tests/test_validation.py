"""Test simple validation functions."""

import numpy as np
import pytest
from portfolio_trajectory.validation import (
    validate_type,
    validate_two_lengths,
    validate_two_ndarray_shapes,
    validate_attribute_type,
    validate_two_attribute_lengths,
    validate_two_attribute_shapes,
    validate_attribute_types,
    validate_attribute_lengths,
    validate_attribute_shapes,
)


class DummyDataClass:
    def __init__(
        self,
        ndarray_1d_a,
        ndarray_1d_b,
        ndarray_2d,
        short_list,
        long_list,
        long_tuple,
        integer,
        floating,
    ):
        self.ndarray_1d_a = ndarray_1d_a
        self.ndarray_1d_b = ndarray_1d_b
        self.ndarray_2d = ndarray_2d
        self.short_list = short_list
        self.long_list = long_list
        self.long_tuple = long_tuple
        self.integer = integer
        self.floating = floating


@pytest.fixture
def dummy_class():
    return DummyDataClass(
        np.array([1, 2]),
        np.array([7, 9]),
        np.array([[19, 12], [27, 42]]),
        [7, 12],
        [85, 11, 10],
        (11, 22, 33),
        42,
        3.0,
    )


def test_validate_type(dummy_class):
    """Test a type validation helper."""

    validate_type("ndarray_1d_a", dummy_class.ndarray_1d_a, np.ndarray)
    validate_type("ndarray_1d_b", dummy_class.ndarray_1d_b, np.ndarray)
    validate_type("ndarray_2d", dummy_class.ndarray_2d, np.ndarray)
    validate_type("short_list", dummy_class.short_list, list)
    validate_type("long_list", dummy_class.long_list, list)
    validate_type("long_tuple", dummy_class.long_tuple, tuple)
    validate_type("integer", dummy_class.integer, int)
    validate_type("floating", dummy_class.floating, float)

    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_1d_a' type ndarray to be int",
    ):
        validate_type("ndarray_1d_a", dummy_class.ndarray_1d_a, int)
    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_1d_b' type ndarray to be tuple",
    ):
        validate_type("ndarray_1d_b", dummy_class.ndarray_1d_b, tuple)
    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_2d' type ndarray to be list",
    ):
        validate_type("ndarray_2d", dummy_class.ndarray_2d, list)
    with pytest.raises(
        TypeError,
        match=r"Expected 'short_list' type list to be tuple",
    ):
        validate_type("short_list", dummy_class.short_list, tuple)
    with pytest.raises(
        TypeError,
        match=r"Expected 'long_list' type list to be str",
    ):
        validate_type("long_list", dummy_class.long_list, str)
    with pytest.raises(
        TypeError,
        match=r"Expected 'long_tuple' type tuple to be list",
    ):
        validate_type("long_tuple", dummy_class.long_tuple, list)
    with pytest.raises(
        TypeError,
        match=r"Expected 'integer' type int to be float",
    ):
        validate_type("integer", dummy_class.integer, float)
    with pytest.raises(
        TypeError,
        match=r"Expected 'floating' type float to be int",
    ):
        validate_type("floating", dummy_class.floating, int)


def test_validate_two_lengths(dummy_class):
    """Test a length validation helper."""

    validate_two_lengths(
        "ndarray_1d_a",
        dummy_class.ndarray_1d_a,
        "ndarray_1d_b",
        dummy_class.ndarray_1d_b,
    )
    validate_two_lengths(
        "ndarray_1d_a",
        dummy_class.ndarray_1d_a,
        "ndarray_2d",
        dummy_class.ndarray_2d,
    )
    validate_two_lengths(
        "short_list",
        dummy_class.short_list,
        "ndarray_1d_b",
        dummy_class.ndarray_1d_b,
    )
    validate_two_lengths(
        "long_tuple",
        dummy_class.long_tuple,
        "long_list",
        dummy_class.long_list,
    )

    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_1d_a' length 2 to match 'long_list' length 3",
    ):
        validate_two_lengths(
            "ndarray_1d_a",
            dummy_class.ndarray_1d_a,
            "long_list",
            dummy_class.long_list,
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'long_tuple' length 3 to match 'ndarray_2d' length 2",
    ):
        validate_two_lengths(
            "long_tuple",
            dummy_class.long_tuple,
            "ndarray_2d",
            dummy_class.ndarray_2d,
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'short_list' length 2 to match 'long_list' length 3",
    ):
        validate_two_lengths(
            "short_list",
            dummy_class.short_list,
            "long_list",
            dummy_class.long_list,
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'long_tuple' length 3 to match 'short_list' length 2",
    ):
        validate_two_lengths(
            "long_tuple",
            dummy_class.long_tuple,
            "short_list",
            dummy_class.short_list,
        )
    with pytest.raises(TypeError, match=r"object of type 'float' has no len\(\)"):
        validate_two_lengths(
            "floating",
            dummy_class.floating,
            "integer",
            dummy_class.integer,
        )


def test_validate_two_ndarray_shapes(dummy_class):
    """Test a shape validation helper."""

    validate_two_ndarray_shapes(
        "ndarray_1d_a",
        dummy_class.ndarray_1d_a,
        "ndarray_1d_b",
        dummy_class.ndarray_1d_b,
    )
    validate_two_ndarray_shapes(
        "ndarray_1d_b",
        dummy_class.ndarray_1d_b,
        "ndarray_1d_a",
        dummy_class.ndarray_1d_a,
    )

    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_1d_a' shape \(2,\) to match 'ndarray_2d' shape \(2, 2\)",
    ):
        validate_two_ndarray_shapes(
            "ndarray_1d_a",
            dummy_class.ndarray_1d_a,
            "ndarray_2d",
            dummy_class.ndarray_2d,
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_2d' shape \(2, 2\) to match 'ndarray_1d_b' shape \(2,\)",
    ):
        validate_two_ndarray_shapes(
            "ndarray_2d",
            dummy_class.ndarray_2d,
            "ndarray_1d_b",
            dummy_class.ndarray_1d_b,
        )

    with pytest.raises(
        TypeError, match=r"Expected 'floating' type float to be ndarray"
    ):
        validate_two_ndarray_shapes(
            "ndarray_2d",
            dummy_class.ndarray_2d,
            "floating",
            dummy_class.floating,
        )
    with pytest.raises(
        TypeError, match=r"Expected 'long_list' type list to be ndarray"
    ):
        validate_two_ndarray_shapes(
            "long_list",
            dummy_class.long_list,
            "long_tuple",
            dummy_class.long_tuple,
        )
    with pytest.raises(
        TypeError, match=r"Expected 'long_tuple' type tuple to be ndarray"
    ):
        validate_two_ndarray_shapes(
            "long_tuple",
            dummy_class.long_tuple,
            "long_list",
            dummy_class.long_list,
        )


def test_validate_attribute_type(dummy_class):
    """Test an attribute type validation helper."""

    validate_attribute_type(dummy_class, "ndarray_1d_a", np.ndarray)
    validate_attribute_type(dummy_class, "ndarray_1d_b", np.ndarray)
    validate_attribute_type(dummy_class, "ndarray_2d", np.ndarray)
    validate_attribute_type(dummy_class, "short_list", list)
    validate_attribute_type(dummy_class, "long_list", list)
    validate_attribute_type(dummy_class, "long_tuple", tuple)
    validate_attribute_type(dummy_class, "integer", int)
    validate_attribute_type(dummy_class, "floating", float)

    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_1d_a' type ndarray to be int",
    ):
        validate_attribute_type(dummy_class, "ndarray_1d_a", int)
    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_1d_b' type ndarray to be tuple",
    ):
        validate_attribute_type(dummy_class, "ndarray_1d_b", tuple)
    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_2d' type ndarray to be list",
    ):
        validate_attribute_type(dummy_class, "ndarray_2d", list)
    with pytest.raises(
        TypeError,
        match=r"Expected 'short_list' type list to be tuple",
    ):
        validate_attribute_type(dummy_class, "short_list", tuple)
    with pytest.raises(
        TypeError,
        match=r"Expected 'long_list' type list to be str",
    ):
        validate_attribute_type(dummy_class, "long_list", str)
    with pytest.raises(
        TypeError,
        match=r"Expected 'long_tuple' type tuple to be list",
    ):
        validate_attribute_type(dummy_class, "long_tuple", list)
    with pytest.raises(
        TypeError,
        match=r"Expected 'integer' type int to be float",
    ):
        validate_attribute_type(dummy_class, "integer", float)
    with pytest.raises(
        TypeError,
        match=r"Expected 'floating' type float to be int",
    ):
        validate_attribute_type(dummy_class, "floating", int)


def test_validate_two_attribute_lengths(dummy_class):
    """Test a pair attribute length validation helper."""

    validate_two_attribute_lengths(
        dummy_class,
        "ndarray_1d_a",
        "ndarray_1d_b",
    )
    validate_two_attribute_lengths(
        dummy_class,
        "ndarray_1d_a",
        "ndarray_2d",
    )
    validate_two_attribute_lengths(
        dummy_class,
        "short_list",
        "ndarray_1d_b",
    )
    validate_two_attribute_lengths(
        dummy_class,
        "long_tuple",
        "long_list",
    )

    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_1d_a' length 2 to match 'long_list' length 3",
    ):
        validate_two_attribute_lengths(
            dummy_class,
            "ndarray_1d_a",
            "long_list",
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'long_tuple' length 3 to match 'ndarray_2d' length 2",
    ):
        validate_two_attribute_lengths(
            dummy_class,
            "long_tuple",
            "ndarray_2d",
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'short_list' length 2 to match 'long_list' length 3",
    ):
        validate_two_attribute_lengths(
            dummy_class,
            "short_list",
            "long_list",
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'long_tuple' length 3 to match 'short_list' length 2",
    ):
        validate_two_attribute_lengths(
            dummy_class,
            "long_tuple",
            "short_list",
        )
    with pytest.raises(TypeError, match=r"object of type 'float' has no len\(\)"):
        validate_two_attribute_lengths(
            dummy_class,
            "floating",
            "integer",
        )


def test_validate_two_attribute_shapes(dummy_class):
    """Test a pair attribute shape validation helper."""

    validate_two_attribute_shapes(
        dummy_class,
        "ndarray_1d_a",
        "ndarray_1d_b",
    )
    validate_two_attribute_shapes(
        dummy_class,
        "ndarray_1d_b",
        "ndarray_1d_a",
    )

    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_1d_a' shape \(2,\) to match 'ndarray_2d' shape \(2, 2\)",
    ):
        validate_two_attribute_shapes(
            dummy_class,
            "ndarray_1d_a",
            "ndarray_2d",
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_2d' shape \(2, 2\) to match 'ndarray_1d_b' shape \(2,\)",
    ):
        validate_two_attribute_shapes(
            dummy_class,
            "ndarray_2d",
            "ndarray_1d_b",
        )

    with pytest.raises(
        TypeError, match=r"Expected 'floating' type float to be ndarray"
    ):
        validate_two_attribute_shapes(
            dummy_class,
            "ndarray_2d",
            "floating",
        )
    with pytest.raises(
        TypeError, match=r"Expected 'long_list' type list to be ndarray"
    ):
        validate_two_attribute_shapes(
            dummy_class,
            "long_list",
            "long_tuple",
        )
    with pytest.raises(
        TypeError, match=r"Expected 'long_tuple' type tuple to be ndarray"
    ):
        validate_two_attribute_shapes(
            dummy_class,
            "long_tuple",
            "long_list",
        )


def test_validate_attribute_types(dummy_class):
    """Test an attribute types validation helper."""

    validate_attribute_types(
        dummy_class,
        {
            "ndarray_1d_a": np.ndarray,
            "ndarray_1d_b": np.ndarray,
            "ndarray_2d": np.ndarray,
            "short_list": list,
            "long_list": list,
            "long_tuple": tuple,
            "integer": int,
            "floating": float,
        },
    )

    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_1d_a' type ndarray to be int",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": int,
                "ndarray_1d_b": np.ndarray,
                "ndarray_2d": np.ndarray,
                "short_list": list,
                "long_list": list,
                "long_tuple": tuple,
                "integer": int,
                "floating": float,
            },
        )
    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_1d_b' type ndarray to be tuple",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": np.ndarray,
                "ndarray_1d_b": tuple,
                "ndarray_2d": np.ndarray,
                "short_list": list,
                "long_list": list,
                "long_tuple": tuple,
                "integer": int,
                "floating": float,
            },
        )
    with pytest.raises(
        TypeError,
        match=r"Expected 'ndarray_2d' type ndarray to be list",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": np.ndarray,
                "ndarray_1d_b": np.ndarray,
                "ndarray_2d": list,
                "short_list": list,
                "long_list": list,
                "long_tuple": tuple,
                "integer": int,
                "floating": float,
            },
        )
    with pytest.raises(
        TypeError,
        match=r"Expected 'short_list' type list to be tuple",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": np.ndarray,
                "ndarray_1d_b": np.ndarray,
                "ndarray_2d": np.ndarray,
                "short_list": tuple,
                "long_list": list,
                "long_tuple": tuple,
                "integer": int,
                "floating": float,
            },
        )
    with pytest.raises(
        TypeError,
        match=r"Expected 'long_list' type list to be str",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": np.ndarray,
                "ndarray_1d_b": np.ndarray,
                "ndarray_2d": np.ndarray,
                "short_list": list,
                "long_list": str,
                "long_tuple": tuple,
                "integer": int,
                "floating": float,
            },
        )
    with pytest.raises(
        TypeError,
        match=r"Expected 'long_tuple' type tuple to be list",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": np.ndarray,
                "ndarray_1d_b": np.ndarray,
                "ndarray_2d": np.ndarray,
                "short_list": list,
                "long_list": list,
                "long_tuple": list,
                "integer": int,
                "floating": float,
            },
        )
    with pytest.raises(
        TypeError,
        match=r"Expected 'integer' type int to be float",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": np.ndarray,
                "ndarray_1d_b": np.ndarray,
                "ndarray_2d": np.ndarray,
                "short_list": list,
                "long_list": list,
                "long_tuple": tuple,
                "integer": float,
                "floating": float,
            },
        )
    with pytest.raises(
        TypeError,
        match=r"Expected 'floating' type float to be int",
    ):
        validate_attribute_types(
            dummy_class,
            {
                "ndarray_1d_a": np.ndarray,
                "ndarray_1d_b": np.ndarray,
                "ndarray_2d": np.ndarray,
                "short_list": list,
                "long_list": list,
                "long_tuple": tuple,
                "integer": int,
                "floating": int,
            },
        )


def test_validate_attribute_lengths(dummy_class):
    """Test an attribute length validation helper."""

    validate_attribute_lengths(
        dummy_class,
        ["ndarray_1d_a", "ndarray_1d_b", "ndarray_2d", "short_list"],
    )
    validate_attribute_lengths(
        dummy_class,
        ["short_list", "ndarray_2d", "ndarray_1d_a"],
    )
    validate_attribute_lengths(
        dummy_class,
        ["long_tuple", "long_list"],
    )
    validate_attribute_lengths(
        dummy_class,
        ["long_list", "long_tuple"],
    )

    with pytest.raises(
        ValueError,
        match=r"Expected 'long_list' length 3 to match 'ndarray_1d_a' length 2",
    ):
        validate_attribute_lengths(
            dummy_class,
            ["ndarray_1d_a", "ndarray_1d_b", "ndarray_2d", "short_list", "long_list"],
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'long_tuple' length 3 to match 'ndarray_2d' length 2",
    ):
        validate_attribute_lengths(
            dummy_class,
            ["ndarray_2d", "ndarray_1d_a", "ndarray_1d_b", "long_tuple", "short_list"],
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'short_list' length 2 to match 'long_list' length 3",
    ):
        validate_attribute_lengths(
            dummy_class,
            ["long_list", "long_tuple", "short_list"],
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'long_tuple' length 3 to match 'short_list' length 2",
    ):
        validate_attribute_lengths(
            dummy_class,
            ["short_list", "long_tuple", "long_list"],
        )
    with pytest.raises(TypeError, match=r"object of type 'float' has no len\(\)"):
        validate_attribute_lengths(
            dummy_class,
            ["long_tuple", "floating", "integer"],
        )


def test_validate_attribute_shapes(dummy_class):
    """Test an attribute shape validation helper."""

    validate_attribute_shapes(
        dummy_class,
        ["ndarray_1d_a", "ndarray_1d_b", "ndarray_1d_a", "ndarray_1d_b"],
    )
    validate_attribute_shapes(
        dummy_class,
        ["ndarray_1d_b", "ndarray_1d_a", "ndarray_1d_a", "ndarray_1d_b"],
    )
    validate_attribute_shapes(
        dummy_class,
        ["ndarray_2d", "ndarray_2d"],
    )

    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_1d_a' shape \(2,\) to match 'ndarray_2d' shape \(2, 2\)",
    ):
        validate_attribute_shapes(
            dummy_class,
            [
                "ndarray_2d",
                "ndarray_2d",
                "ndarray_1d_a",
                "ndarray_1d_b",
            ],
        )
    with pytest.raises(
        ValueError,
        match=r"Expected 'ndarray_2d' shape \(2, 2\) to match 'ndarray_1d_b' shape \(2,\)",
    ):
        validate_attribute_shapes(
            dummy_class,
            [
                "ndarray_1d_b",
                "ndarray_1d_a",
                "ndarray_2d",
                "ndarray_1d_b",
            ],
        )

    with pytest.raises(TypeError, match=r"Expected 'integer' type int to be ndarray"):
        validate_attribute_shapes(
            dummy_class,
            [
                "ndarray_1d_b",
                "ndarray_1d_a",
                "integer",
            ],
        )
    with pytest.raises(
        TypeError, match=r"Expected 'long_list' type list to be ndarray"
    ):
        validate_attribute_shapes(
            dummy_class,
            [
                "ndarray_2d",
                "long_list",
                "long_tuple",
            ],
        )
    with pytest.raises(
        TypeError, match=r"Expected 'long_tuple' type tuple to be ndarray"
    ):
        validate_attribute_shapes(
            dummy_class,
            [
                "ndarray_2d",
                "long_tuple",
                "long_list",
            ],
        )
