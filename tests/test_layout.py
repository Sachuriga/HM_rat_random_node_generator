import pytest

from maze_layout import DEFAULT_LAYOUT, parse_layout


@pytest.mark.parametrize("data, message", [
    (b"101,0,1\n101,0,2", "Duplicate"),
    (b"101,0,nan", "finite"),
    (b"101,0", "Line 1"),
    (b"601,0,0", "Unknown island"),
    (b"101,0,0", "Missing bridge"),
    (DEFAULT_LAYOUT.read_bytes() + b"\n125,9999,9999", "unreachable"),
])
def test_invalid_layout(data, message):
    with pytest.raises(ValueError, match=message):
        parse_layout(data)
