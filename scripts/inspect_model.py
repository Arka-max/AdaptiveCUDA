import json
import struct
import math
from pathlib import Path


model_path = Path(
    "models/smollm2-135m/model.safetensors"
)

with open(model_path, "rb") as file:

    header_size = struct.unpack(
        "<Q", file.read(8)
    )[0]

    header_bytes = file.read(header_size)

    header = json.loads(
        header_bytes.decode("utf-8")
    )


total_tensors = 0
total_parameters = 0
total_bytes = 0

data_types = set()


print("SmolLM2 Model Inspection")
print("----------------------------")

print("Header size:", header_size)
print("Data start offset:", 8 + header_size)


for name, metadata in header.items():

    if name == "__metadata__":
        continue

    dtype = metadata["dtype"]
    shape = metadata["shape"]

    start, end = metadata["data_offsets"]

    num_elements = math.prod(shape)

    num_bytes = end - start

    total_tensors += 1

    total_parameters += num_elements

    total_bytes += num_bytes

    data_types.add(dtype)

    if name.startswith("model.layers.0."):

        print("\nTensor:", name)
        print("Shape:", shape)
        print("Data type:", dtype)
        print("Parameters:", num_elements)
        print("Bytes:", num_bytes)


print("\nModel Summary")
print("----------------------------")

print("Total tensors:", total_tensors)

print("Total parameters:", total_parameters)

print("Data types:", data_types)

print(
    "Weight storage:",
    round(total_bytes / (1024 ** 2), 2),
    "MiB"
)

print(
    "Estimated FP32 storage:",
    round(total_parameters * 4 / (1024 ** 2), 2),
    "MiB"
)