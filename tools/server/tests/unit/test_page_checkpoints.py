import os
import struct

import pytest
from utils import *

# Continuum fork: a saved page keeps its context checkpoints in a `<file>.ckpt` sidecar (server-context-page.inc),
# not upstream's in-file appendix. This is upstream's damaged-appendix test (#26004) on the format the fork writes:
# a damaged sidecar is refused before anything is allocated for it, or its checkpoints dropped when they fail to
# load, and the server keeps serving.
#
# sidecar: magic 'CKPT' (4) version (4) count (4), then per checkpoint n_tokens (i64) pos_min (i32) pos_max (i32)
# and the target, draft and speculative sizes (3 x u64), followed by those three blobs.
SIDECAR_MAGIC = 0x434B5054
ENTRY_HEADER = struct.calcsize("<qiiQQQ")

server = ServerPreset.tinygemma3()


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinygemma3()
    server.slot_save_path = str(tmp_path)
    server.temperature = 0.0
    server.cache_ram = 0
    # Keep the first prompt checkpoint before the divergence point.
    server.n_ubatch = 32


def parse_sidecar(data):
    magic, version, count = struct.unpack_from("<III", data, 0)
    assert (magic, version) == (SIDECAR_MAGIC, 1)
    entries = []
    pos = 12
    for _ in range(count):
        start = pos
        sz_tgt, sz_dft, sz_spec = struct.unpack_from("<QQQ", data, pos + 16)
        tgt = pos + ENTRY_HEADER
        pos = tgt + sz_tgt + sz_dft + sz_spec
        entries.append((start, tgt, sz_tgt, pos))
    assert pos == len(data)
    return entries


# what this catches: the fork's sidecar reader once bounded each blob by a fixed cap (64 GiB) and allocated it
# before reading, so a damaged size field asked for gigabytes on restore; and a damaged sidecar must never cost
# the server, only the checkpoints it held
@pytest.mark.parametrize("damage", ["oversized_blob", "empty_target", "corrupt_state", "many_checkpoints"])
def test_page_restore_damaged_checkpoint_sidecar(damage):
    server.start()
    base = "The quick brown fox jumps over the lazy dog. " * 20
    first = base + "The first ending of this story is a happy one."
    second = base + "But the second ending was different and sad."

    def complete(prompt):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "id_slot": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        return res.body

    complete(first)
    n_live = complete(second)["timings"]["prompt_n"]
    assert server.make_request("POST", "/slots/1?action=erase").status_code == 200
    complete(first)
    assert server.make_request("POST", "/slots/1?action=save", data={"filename": "ckpt_damaged.bin"}).status_code == 200

    path = os.path.join(server.slot_save_path, "ckpt_damaged.bin.ckpt")
    with open(path, "rb") as f:
        data = bytearray(f.read())
    entries = parse_sidecar(data)
    assert entries, "the save kept no checkpoint to damage"

    if damage == "oversized_blob":
        # the first target blob declares a size that cannot be allocated: refused before allocating
        data = data[:entries[0][0] + 16] + struct.pack("<Q", 1 << 62) + data[entries[0][0] + 24:]
    elif damage == "empty_target":
        # the target blobs are removed and their size set to 0: a valid save never writes an empty target state
        for start, tgt, sz_tgt, _ in reversed(entries):
            data = data[:start + 16] + struct.pack("<Q", 0) + data[start + 24:tgt] + data[tgt + sz_tgt:]
    elif damage == "corrupt_state":
        # the sizes are intact, but the target states do not load
        for _, tgt, _, _ in entries:
            struct.pack_into("<I", data, tgt, 0xdeadbeef)
    else:
        # more than 1024 entries: one-byte fillers that never match go first, the real checkpoints stay last
        filler = struct.pack("<qiiQQQB", 0, 0, 1 << 30, 1, 0, 0, 0)
        data = data[:12] + filler * (1025 - len(entries)) + data[12:]
        struct.pack_into("<I", data, 8, 1025)

    with open(path, "wb") as f:
        f.write(data)

    res = server.make_request("POST", "/slots/1?action=restore", data={"filename": "ckpt_damaged.bin"})
    assert res.status_code == 200, res.body

    n_after = complete(second)["timings"]["prompt_n"]
    if damage == "many_checkpoints":
        assert n_after == n_live, "the real checkpoints past the fillers were not used"
    else:
        assert n_after > n_live, "a damaged checkpoint was used"
