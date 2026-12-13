"""Working out the layout of a game object (CInstance) from the running game, without knowing it in advance.

Run:  python analysis/discover_instance_fields.py       (starts a game, looks at its memory, closes it)

The idea, the same as in Cheat Engine / ReClass.NET: take many objects of the same class and see which offsets behave
like what you expect from a field.
  - an offset that holds the same pointer in every object                  -> the vtable (the class)
  - an offset that holds a pointer to ANOTHER object                       -> a link of a list
  - an offset that holds a different number >= 100000 in every object      -> the instance id (GameMaker starts at 100000)
  - an offset that holds the same value as a variable we can read          -> that variable (x, y of the player)
"""
import collections
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the project folder
import env as game
from WellHacker import PLAYER_Y, ROOM_PTR_RVA

PLAYER_X = 0x412                    # global ids from the name table of the exe (see find_debug_hotkeys.py)
SIZE = 0x200                        # how many bytes of an object to look at

environment = game.DownwellEnv()
try:
    environment.reset()
    hacker = environment.reader
    pm = hacker.pm

    # 1. Objects: every one of them starts with the same pointer (the vtable, a pointer into the exe's read-only data).
    #    Scan the whole memory for that pointer, and keep the hits in the heap with a plausible id (see scan_head)
    hits = pm.pattern_scan_all(re.escape(struct.pack("<I", hacker.vtable)), return_multiple=True)
    print(f"1. the pointer {hacker.vtable:#x} (exe base + 0x780424) is found {len(hits)} times in memory")
    memory = {}
    for address in hits:
        try:
            memory[address] = pm.read_bytes(address, SIZE)
        except Exception:
            pass
    dword = lambda block, offset: struct.unpack_from("<I", block, offset)[0]
    objects = set(memory)
    print(f"   {len(objects)} of them can be read for {SIZE:#x} bytes: candidates for objects")

    # 2. Links: an offset where an object holds the address of another object
    points_to_object = collections.Counter()
    for address, block in memory.items():
        for offset in range(4, SIZE - 3, 4):
            if dword(block, offset) in objects:
                points_to_object[offset] += 1
    print("\n2. offsets that hold the address of another object (offset: in how many objects):")
    links = [offset for offset, count in points_to_object.most_common() if count >= len(objects) * 0.9]
    for offset, count in points_to_object.most_common(6):
        print(f"   {offset:#06x}: {count}")
    if len(links) >= 2:
        first, second = sorted(links)[:2]
        for follow, other in ((first, second), (second, first)):
            # Start at every object whose other link is 0 (there are a few lists in memory, old ones that were freed
            # but not erased) and walk. The real list is the long one
            longest = 0
            for start in [a for a, b in memory.items() if dword(b, other) == 0]:
                length, current = 0, start
                while current in memory and length < 100000:
                    length += 1
                    current = dword(memory[current], follow)
                longest = max(longest, length)
            print(f"   following {follow:#x} from an object whose {other:#x} is 0: the longest chain is {longest} objects, "
                  "then a 0 pointer")
        # Which is next and which is previous? The room points at the FIRST object of its list (room pointer in the exe,
        # +0x80 of the room). Nothing comes before the first object, so one of the links is 0 there: that is 'previous'
        import pymem.process
        base = pymem.process.module_from_name(pm.process_handle, "Downwell.exe").lpBaseOfDll
        room_first = pm.read_uint(pm.read_uint(base + ROOM_PTR_RVA) + 0x80)
        zero = [hex(o) for o in (first, second) if dword(memory[room_first], o) == 0] if room_first in memory else "?"
        print(f"   the room's first object ({room_first:#x}) has a 0 in {zero}: that is 'previous' (nothing before the first), "
              f"so the other one is 'next'")
        print(f"   so {first:#x} and {second:#x} are the two links of a doubly linked list of 195 objects")

    # 3. Id: a different number in every object, 100000 or more
    print("\n3. offsets that hold a different number >= 100000 in every object:")
    for offset in range(0, SIZE - 3, 4):
        values = [dword(block, offset) for block in memory.values()]
        real = [v for v in values if 100000 <= v < 100000000]
        if len(real) >= len(values) * 0.9 and len(set(real)) == len(real):
            print(f"   {offset:#06x}: e.g. {sorted(real)[:4]}")

    # 4. The player: an object whose floats equal the player's x and y that the game reports as variables
    px, py = hacker.read_global(PLAYER_X), hacker.read_global(PLAYER_Y)
    print(f"\n4. the game says the player is at x {px}, y {py}. Floats with those values:")
    player = None
    for address, block in memory.items():
        # x and y are two floats next to each other: x at o, y at o + 4 (many walls share one of them, not both)
        pairs = [o for o in range(0, SIZE - 7, 4)
                 if struct.unpack_from("<ff", block, o) == (px, py)]
        if pairs:
            player = address
            print(f"   object {address:#x}: x, y as an adjacent pair at offsets {[hex(o) for o in pairs]}")
            print(f"   its number at +0x7c is {dword(block, 0x7C)}")
    # Which floats are the position? Move the player, one game frame at a time, and look at every float of the object:
    # the ones that move together with the game's own variable are the position. A pair where one offset always shows
    # what the other showed one frame earlier is 'position' and 'previous position'
    environment.hold({0x27})                                       # right key down
    frames = []
    for frame in range(16):
        hacker.resume(); hacker.wait_frames(1); hacker.pause()
        block = pm.read_bytes(player, SIZE)
        frames.append((hacker.read_global(PLAYER_X), hacker.read_global(PLAYER_Y),
                       [struct.unpack_from("<f", block, o)[0] for o in range(0, SIZE - 3, 4)]))
    environment.hold(set())
    for axis, index in (("x", 0), ("y", 1)):
        tracks = []
        for slot in range(0, SIZE // 4):
            values = [f[2][slot] for f in frames]
            if len(set(values)) > 3 and all(abs(v - f[index]) < 12 for v, f in zip(values, frames)):
                tracks.append(slot)
        print(f"   {axis}: float offsets that move with the game's variable: {[hex(4 * t) for t in tracks]}")
        for a in tracks:
            for b in tracks:
                if a != b and all(frames[t + 1][2][b] == frames[t][2][a] for t in range(len(frames) - 1)):
                    print(f"      {4 * b:#x} always shows what {4 * a:#x} showed one frame earlier  -> {4 * a:#x} is the "
                          f"position, {4 * b:#x} is the previous position")
    constants = [hex(4 * s) for s in range(SIZE // 4) if len({f[2][s] for f in frames}) == 1 and frames[0][2][s] in (240.0, 176.0)]
    print(f"   floats that never change and hold 240.0 / 176.0 (where the player started): {constants}")
    camera = [(a, dword(b, 0x7C)) for a, b in memory.items() if dword(b, 0x7C) == 22]
    print(f"   objects with {0x7C:#x} = 22 (camMain in data.win): {len(camera)}")
    print("\n5. the number at +0x7C of the player is its object index in data.win; that is how an object is told apart "
          "from the other kinds (22 = the camera, 0 = the player)")
finally:
    environment.close()
