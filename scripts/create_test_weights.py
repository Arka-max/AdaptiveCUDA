import json
import struct
from pathlib import Path

header = {
    "q_proj.weight": {
        "dtype": "F32",
        "shape": [2, 3],
        "data_offsets": [0, 24]
    },

    "k_proj.weight": {
        "dtype": "F32",
        "shape": [2, 2],
        "data_offsets": [24, 40]
    },

    "v_proj.weight": {
        "dtype": "F32",
        "shape": [3, 2],
        "data_offsets": [40, 64]
    }
}

weights = [
    1.0, 2.0, 3.0,
    4.0, 5.0, 6.0,

    7.0, 8.0,
    9.0, 10.0,

    11.0, 12.0,
    13.0, 14.0,
    15.0, 16.0
]

header_bytes = json.dumps(header).encode("utf-8")

padding = (8 - len(header_bytes) % 8) % 8

header_bytes += b" " * padding

header_size = len(header_bytes)

output_path = Path("models/test_weights.safetensors")

with open(output_path, "wb") as file:

    file.write(struct.pack("<Q", header_size))

    file.write(header_bytes)

    for value in weights:
        file.write(struct.pack("<f", value))

print("Safetensors file created successfully!")

print("Header size:", header_size)
print("Data start offset:", 8 + header_size)
print("Total weights:", len(weights))
print("Total weight bytes:", len(weights) * 4)
print("File size:", output_path.stat().st_size)