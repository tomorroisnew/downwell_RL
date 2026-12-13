"""How the id of a variable (0x3FF = playerHp) becomes an address in the memory of the running game.

Run:  python analysis/walk_global_variable.py          (starts a game, walks the memory, closes it)

WellHacker._global_address does the same walk, this one prints every step.
"""
import os
import struct
import sys

import pymem.process

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the project folder
import env as game
from WellHacker import WellHacker, GLOBAL_PTR_RVA, HP

VARIABLE_ID = int(sys.argv[1], 16) if len(sys.argv) > 1 else HP     # 0x3FF, playerHp in the name table of the exe

environment = game.DownwellEnv()
try:
    environment.reset()
    hacker = environment.reader
    pm = hacker.pm
    base = pymem.process.module_from_name(pm.process_handle, "Downwell.exe").lpBaseOfDll

    # 1. The exe has a fixed spot that holds a pointer to the 'global' instance (the object that owns every global.xxx)
    pointer_spot = base + GLOBAL_PTR_RVA
    instance = pm.read_uint(pointer_spot)
    print(f"1. exe base {base:#x} + {GLOBAL_PTR_RVA:#x} = {pointer_spot:#x}   holds the global instance: {instance:#x}")

    # 2. The instance keeps its variables in a hash map, the pointer to it is 0x2C into the instance
    table = pm.read_uint(instance + 0x2C)
    mask = pm.read_uint(table + 8)
    entries = pm.read_uint(table + 0x10)
    print(f"2. instance + 0x2c = {table:#x}   the map. map+8 = mask {mask:#x} (so {mask + 1} slots), map+0x10 = slots at {entries:#x}")

    # 3. Every slot is 12 bytes: a pointer to the value, the variable id, a hash. The slot with our id is the variable
    raw = pm.read_bytes(entries, (mask + 1) * 12)
    for slot in range(mask + 1):
        value_pointer, variable_id, hash_ = struct.unpack_from("<IiI", raw, slot * 12)
        if hash_ and variable_id == VARIABLE_ID:
            break
    print(f"3. slot {slot} of {mask + 1} (at {entries + slot * 12:#x}) has id {variable_id:#x}: "
          f"pointer to the value {value_pointer:#x}, hash {hash_:#x}")
    print(f"   (id & mask = {VARIABLE_ID & mask}: {'the slot is where a hash lookup by id would start' if VARIABLE_ID & mask == slot else 'not simply id & mask'})")

    # 4. The value is an RValue, 16 bytes: a double, some flags, and the kind (0 = a number)
    number, flags, kind = struct.unpack("<dII", pm.read_bytes(value_pointer, 16))
    print(f"4. the value at {value_pointer:#x}: double {number}, flags {flags:#x}, kind {kind} (0 = real)")
    print(f"   read_global({VARIABLE_ID:#x}) says {hacker.read_global(VARIABLE_ID)}   <- the same number")

    # It is just memory: overwriting the double changes the variable in the game (here: back to the same value)
    pm.write_bytes(value_pointer, struct.pack("<d", number), 8)
finally:
    environment.close()
