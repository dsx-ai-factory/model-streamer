# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0
"""Stream a safetensors file into a state_dict, renaming keys, and load it into a module.

Runs on CPU. Writes a small checkpoint to a temporary directory, so it needs no model:

    python3 examples/stream_safetensors_to_state_dict.py

Needs runai-model-streamer, torch and safetensors.
"""

import os
import tempfile

import torch
from safetensors.torch import load_file, save_file

from runai_model_streamer import SafetensorsStreamer


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)
        self.proj = torch.nn.Linear(8, 4)


# The checkpoint uses other names than the module, as checkpoints exported by another
# framework often do. The mapping is applied to each name as the tensor arrives.
KEY_MAPPING = {
    "model.embed_tokens.": "embed.",
    "model.output.": "proj.",
}


def map_key(name: str) -> str:
    for old, new in KEY_MAPPING.items():
        if name.startswith(old):
            return new + name[len(old):]
    return name


def write_checkpoint(path: str) -> None:
    source = TinyModel()
    inverse = {new: old for old, new in KEY_MAPPING.items()}
    tensors = {}
    for name, tensor in source.state_dict().items():
        prefix = name.split(".")[0] + "."
        tensors[inverse[prefix] + name[len(prefix):]] = tensor
    save_file(tensors, path)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.safetensors")
        write_checkpoint(path)

        state_dict = {}
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(path)
            for name, tensor in streamer.get_tensors():
                # owned=True (the default): the tensor is ours to keep after the loop and
                # after the streamer closes, so it goes into the dict without a clone.
                # To place it on a device, use tensor.to(device) here.
                state_dict[map_key(name)] = tensor

        expected = {map_key(name): tensor for name, tensor in load_file(path).items()}
        assert state_dict.keys() == expected.keys(), (sorted(state_dict), sorted(expected))
        for name, tensor in expected.items():
            assert torch.equal(state_dict[name], tensor), name

        model = TinyModel()
        model.load_state_dict(state_dict, strict=True)
        for name, tensor in model.state_dict().items():
            assert torch.equal(tensor, expected[name]), name

    print(f"Loaded {len(state_dict)} tensors into TinyModel: {sorted(state_dict)}")


if __name__ == "__main__":
    main()
