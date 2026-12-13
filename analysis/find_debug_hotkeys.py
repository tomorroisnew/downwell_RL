"""How the debug variable and the debug hotkeys of Downwell (GOG, YoYo Compiler / YYC build) were found, as a script.

Run:  python analysis/find_debug_hotkeys.py "D:\\gog\\Downwell\\Downwell.exe"

No libraries needed. YYC turns the GameMaker code into native x86 code, but the exe still carries the NAMES of
everything, because the runtime looks variables and scripts up by name. Three steps use that:

  1. A table of {pointer to name, variable id} in .data  -> the id of global.debugMode (what WellHacker overwrites)
  2. A table of {pointer to name, function address}      -> the compiled code of every event, e.g.
     gml_Object_objControlerN_KeyPress_82. The number in KeyPress_NN is the key code: 82 = 0x52 = 'R', 49 = '1'
  3. Reading those functions: they fetch variable 0x13F, test it, and jump over the real work when it is 0
"""
import re
import struct
import sys

EXE = sys.argv[1] if len(sys.argv) > 1 else r"D:\gog\Downwell\Downwell.exe"
data = open(EXE, "rb").read()

# --- PE file: sections, to turn addresses (virtual address, as seen in memory) into file offsets and back ---------
pe = struct.unpack_from("<I", data, 0x3C)[0]
sections_count, optional_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
image_base = struct.unpack_from("<I", data, pe + 24 + 28)[0]
sections = []
for i in range(sections_count):
    name, size, rva, raw_size, raw_ptr = struct.unpack_from("<8sIIII", data, pe + 24 + optional_size + 40 * i)
    sections.append((name.rstrip(b"\0").decode(), rva, max(size, raw_size), raw_ptr))


def to_va(offset):
    for _, rva, size, raw_ptr in sections:
        if raw_ptr <= offset < raw_ptr + size:
            return image_base + rva + offset - raw_ptr


def to_offset(va):
    for _, rva, size, raw_ptr in sections:
        if rva <= va - image_base < rva + size:
            return raw_ptr + va - image_base - rva


def section(va):
    for name, rva, size, _ in sections:
        if rva <= va - image_base < rva + size:
            return name


def string_va(text):
    """Address of a C string in the exe (the names sit one after the other, separated by 0 bytes)"""
    found = data.find(b"\0" + text.encode() + b"\0")
    return to_va(found + 1)


def pointers_to(va):
    """Every place in the file that holds this address: tables of names are arrays of pointers"""
    return [to_va(m.start()) for m in re.finditer(re.escape(struct.pack("<I", va)), data) if m.start() % 4 == 0]


def dwords(va, first, count):
    return struct.unpack_from(f"<{count}I", data, to_offset(va) + 4 * first)


print(f"image base {image_base:#x}, sections: " + ", ".join(name for name, *_ in sections))

# --- 1. the variable table ----------------------------------------------------------------------------------------
print("\n1. Variables: a table in .data of {pointer to name, id}")
for name in ("debugMode", "playerHp", "death", "level"):
    for entry in pointers_to(string_va(name)):
        if section(entry) == ".data":
            _, variable_id = dwords(entry, 0, 2)
            print(f"   {name:10s} id {variable_id:#06x}   (table entry at {entry:#x})")
DEBUG_MODE_ID = [dwords(e, 1, 1)[0] for e in pointers_to(string_va("debugMode")) if section(e) == ".data"][0]

# --- 2. the event table ---------------------------------------------------------------------------------------------
print("\n2. Events and scripts: a table in .data of {pointer to name, address of the compiled function}")
FUNCTIONS = {}
for name in ("gml_Object_objControlerN_KeyPress_82", "gml_Object_objPlayer_n_KeyPress_49", "gml_Script_ResetPlayer",
             "gml_Script_BackToSurface", "gml_Script_scrNextLevel"):
    for entry in pointers_to(string_va(name)):
        if section(entry) == ".data":
            _, function = dwords(entry, 0, 2)
            nxt = dwords(entry, 3, 1)[0]                       # the next entry's function: where this one ends
            FUNCTIONS[name] = (function, nxt)
            print(f"   {name:40s} -> code at {function:#x}")

print("\n   KeyPress_82 -> 82 = 0x52 = 'R' (virtual-key code), KeyPress_49 -> 49 = 0x31 = '1'")

# --- 3. the code of the two hotkeys ---------------------------------------------------------------------------------
print(f"\n3. Do they check debugMode? Looking for its id ({DEBUG_MODE_ID:#x}) in the code, and the jump after it")
names = {FUNCTIONS[n][0]: n.replace("gml_Script_", "") for n in FUNCTIONS if n.startswith("gml_Script_")}
for event in ("gml_Object_objControlerN_KeyPress_82", "gml_Object_objPlayer_n_KeyPress_49"):
    start, end = FUNCTIONS[event]
    code = data[to_offset(start): to_offset(start) + end - start]
    read = code.find(struct.pack("<I", DEBUG_MODE_ID))
    print(f"   {event}: variable {DEBUG_MODE_ID:#x} is fetched at +{read:#x}")
    # The pattern the compiler makes for  if (global.debugMode) { ... }:  call <truthy>; test al, al; jz <end of if>
    for i in range(read, len(code) - 8):
        if code[i + 5: i + 7] == b"\x84\xc0" and code[i] == 0xE8:
            if code[i + 7] == 0x0F and code[i + 8] == 0x84:      # jz rel32
                jump, target = i + 7, i + 13 + struct.unpack_from("<i", code, i + 9)[0]
            elif code[i + 7] == 0x74:                            # jz rel8
                jump, target = i + 7, i + 9 + struct.unpack_from("<b", code, i + 8)[0]
            else:
                continue
            print(f"      +{i:#x}: call (value -> true/false), test al,al, jz at +{jump:#x} to +{target:#x}")
            for j in range(len(code) - 4):
                if code[j] == 0xE8:
                    callee = (start + j + 5 + struct.unpack_from("<i", code, j + 1)[0]) & 0xFFFFFFFF
                    if callee in names:
                        print(f"      +{j:#x}: calls {names[callee]}   "
                              f"{'(skipped when debugMode is 0)' if j < target else '(not skipped)'}")
            break

# --- 4. every debug hotkey ------------------------------------------------------------------------------------------
# All the key-press events are in the same table. The ones whose code fetches variable debugMode are the debug hotkeys
print("\n4. All key-press events that read debugMode (the debug hotkeys):")
data_section = [s for s in sections if s[0] == ".data"][0]
entries = []                                             # (function address, name) of every function in the table
start_offset, size = data_section[3], data_section[2]
for offset in range(start_offset, min(start_offset + size, len(data)) - 8, 4):   # .data is bigger in memory than in the file
    name_va, function = struct.unpack_from("<II", data, offset)
    name_offset = to_offset(name_va) if section(name_va) == ".rdata" else None
    if name_offset is not None and section(function) == ".text" and data[name_offset:name_offset + 4] == b"gml_":
        entries.append((function, data[name_offset:data.index(b"\0", name_offset)].decode()))
entries = sorted(set(entries))
hotkeys = []
for index, (function, name) in enumerate(entries):
    key = re.search(r"_(KeyPress|Keyboard|KeyRelease)_(\d+)$", name)
    if key and key.group(1) == "KeyPress":
        end = entries[index + 1][0] if index + 1 < len(entries) else function + 4096
        code = data[to_offset(function): to_offset(function) + end - function]
        if struct.pack("<I", DEBUG_MODE_ID) in code:
            hotkeys.append((int(key.group(2)), name))
for code_number, name in sorted(hotkeys):
    shown = chr(code_number) if 48 <= code_number <= 90 else "?"
    print(f"   key {code_number:3d} = {code_number:#04x} '{shown}'   {name.replace('gml_Object_', '')}")
