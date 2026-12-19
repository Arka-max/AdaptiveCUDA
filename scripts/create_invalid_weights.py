import json
import struct
from pathlib import Path


def create_file(filename, dtype, shape, offsets, data):

    header = {
        "test.weight": {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": offsets
        }
    }

    header_bytes = json.dumps(header).encode("utf-8")

    padding = (8 - len(header_bytes) % 8) % 8

    header_bytes += b" " * padding

    output_path = Path("models") / filename

    with open(output_path, "wb") as file:

        file.write(struct.pack("<Q", len(header_bytes)))

        file.write(header_bytes)

        file.write(data)

    print("Created:", filename)


create_file(
    "invalid_shape.safetensors",
    "F32",
    [-2, 3],
    [0, 24],
    bytes(24)
)

create_file(
    "invalid_offsets.safetensors",
    "F32",
    [2, 3],
    [24, 0],
    bytes(24)
)

create_file(
    "invalid_size.safetensors",
    "F32",
    [2, 3],
    [0, 16],
    bytes(16)
)

create_file(
    "unsupported_dtype.safetensors",
    "F16",
    [2, 3],
    [0, 12],
    bytes(12)
)