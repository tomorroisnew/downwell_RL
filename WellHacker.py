from pymem import Pymem
import pymem.process
import ctypes
import re
import struct
import time
from ctypes import wintypes

VTABLE_RVA = 0x780424   # 0x1280424 when the exe is loaded at 0xB00000. The exe loads at a different address in every process
# All objects inherit CInstance : YYObjectBase : CInstanceBase, so they all have the same field at offset zero which is the vtable

ROOM_PTR_RVA = 0xB405B8    # [exe base + this] -> the current room, room + 0x80 -> the first instance of the list
SPEED_RVA = 0xB40668       # [exe base + this] = the game speed in frames per second (a double, 60 normally)
GLOBAL_PTR_RVA = 0x9248A8   # [exe base + this] -> the global instance, its variables are found by id (see read_global)

# Global variable ids (from the exe's name/id table)
HP, HP_MAX = 0x3FF, 0x400
DEATH = 0x13C        # 0 -> 1 one frame after hp reaches 0
GEMS = 0x202         # gems this run
LEVEL = 0x2D9        # 1 in the first level of the well, y restarts at the top of each level
PLAYER_Y = 0x414     # y of the player in the current level
FRAME = 0x203        # goes up by 1 every game frame, used to step exactly N frames
DEBUG_MODE = 0x13F   # while it is 1 the debug hotkeys work (R restarts the run, 1 goes to level 1)

UPGRADE_SLOTS = 21
# The gun module. Not a single id: picking one up rewrites a block of numbers (damage, spread, recoil...), so the
# slots below are used as a fingerprint of the gun. Offsets from the ammo slot. Found with Puncher, Shotgun and Triple,
# they differ between the guns and stayed the same for 30 s of play, but which number means what is not known
GUN_OFFSETS = [-0x750, -0x740, -0x730, -0x6e0, -0x6d0, -0x6c0, -0x6b0, -0x6a0, -0x690, -0x680, -0x670, -0x660,
               -0x650, -0x640, -0x630, -0x610, -0x5e0, -0x380]

class WellHacker:
    def __init__(self, pid):
        self.pm = Pymem(pid)
        self._global_cache = {}
        exe = pymem.process.module_from_name(self.pm.process_handle, "Downwell.exe")
        self.vtable = exe.lpBaseOfDll + VTABLE_RVA   # the vtable of CInstance, in this process
        self.base = exe.lpBaseOfDll
        self.speed = None   # the speed set with set_speed, ensure_speed() puts it back when the game changes it
        self._hwnd = None
        self.frame_time = 1 / 45   # seconds per game frame, measured while stepping
        ctypes.windll.winmm.timeBeginPeriod(1)       # sleep() sleeps 1 ms instead of 15 ms

    def find_head(self, scan=True):
        """The room keeps the first instance of the list, which takes a fraction of a millisecond. If that does not
        give a list with the player in it (loading), scan the memory for it instead (see scan_head, 0.6 - 1.4 s, and
        every game waits for it). With scan=False there is no scan and a RuntimeError instead: in a menu or while a
        level loads the scan finds no player either, so it only costs time"""
        try:
            base = pymem.process.module_from_name(self.pm.process_handle, "Downwell.exe").lpBaseOfDll
            head = self.pm.read_uint(self.pm.read_uint(base + ROOM_PTR_RVA) + 0x80)
            if head and self.pm.read_uint(head) == self.vtable and self.pm.read_uint(head + 0x134) == 0:
                if any(object['type_id'] == 0 for object in self.get_objects(head)):
                    return head
        except Exception:
            pass
        if not scan:
            raise RuntimeError("The room has no instance list with a player yet")
        return self.scan_head()

    def scan_head(self):
        """
        find an object, then iterate its linked list until we find the first instance.
        The `previous` is at offset 0x134. `next` is at 0x130
        """
        pattern = re.escape(struct.pack("<I", self.vtable)) # Little endian
        instances = self.pm.pattern_scan_all(pattern, return_multiple=True)
        # Other hits are code (mov [reg], VTABLE_ADDRESS) in the exe or in dlls, not instances. A real instance has
        # a unique id (+0x78) of 100000 or more, and the fake ones show random bytes there
        exe = pymem.process.module_from_name(self.pm.process_handle, "Downwell.exe")
        real = []
        for address in instances:
            if exe.lpBaseOfDll <= address < exe.lpBaseOfDll + exe.SizeOfImage:   # code or data of the exe itself
                continue
            try:
                if 100000 <= self.pm.read_uint(address + 0x78) < 100000000:
                    real.append(address)
            except Exception:
                pass
        instances = real

        # Walk the `previous` chain of every candidate to its head (skipping candidates already seen on a chain).
        # There can be a few separate chains, the right one is the one with the player (type 0) and the camera (type 22)
        seen = set()
        heads = []
        for instance in instances:
            if instance in seen:
                continue
            try:
                chain = []
                for _ in range(100000):
                    if self.pm.read_uint(instance) != self.vtable or not 0 <= self.pm.read_int(instance + 0x7C) < 2000:
                        chain = None
                        break
                    chain.append(instance)
                    previous = self.pm.read_uint(instance + 0x134)
                    if previous == 0 or previous in seen:
                        break
                    instance = previous
                if chain:
                    seen.update(chain)
                    if previous == 0:
                        heads.append(chain[-1])
            except Exception:
                pass

        best, best_score = None, -1
        for head in heads:
            try:
                objects = self.get_objects(head)
            except Exception:
                continue
            types = {object['type_id'] for object in objects}
            score = len(objects) + (1000 if 0 in types and 22 in types else 0)
            if score > best_score:
                best, best_score = head, score
        if best is None:
            raise RuntimeError("No instance list found, is the game in a level?")
        return best

    # --- global variables -------------------------------------------------------------------------------
    def read_global(self, var_id):
        """The globals live in a hash map on the global instance: +0x2C -> map, map+8 = mask, map+0x10 = entries,
        every entry is 12 bytes: a pointer to the value (an RValue), the variable id and a hash."""
        address = self._global_address(var_id)
        if not address:
            return None
        try:
            return struct.unpack("<d", self.pm.read_bytes(address, 8))[0]
        except Exception:
            self._global_cache.clear()   # the slot was freed
            return None

    def write_global(self, var_id, value):
        address = self._global_address(var_id)
        self.pm.write_bytes(address, struct.pack("<d", float(value)), 8)
        self.pm.write_bytes(address + 12, struct.pack("<I", 0), 4)   # kind 0 = real

    def _global_address(self, var_id):
        if var_id in self._global_cache:
            return self._global_cache[var_id]
        base = pymem.process.module_from_name(self.pm.process_handle, "Downwell.exe").lpBaseOfDll
        instance = self.pm.read_uint(base + GLOBAL_PTR_RVA)
        table = self.pm.read_uint(instance + 0x2C)
        if not table:
            return 0
        mask = self.pm.read_uint(table + 8)
        entries = self.pm.read_bytes(self.pm.read_uint(table + 0x10), (mask + 1) * 12)
        for i in range(mask + 1):
            value, key, hash = struct.unpack_from("<IiI", entries, i * 12)
            if hash and key == var_id:
                self._global_cache[var_id] = value
                return value
        return 0

    # --- controlling the game ---------------------------------------------------------------------------
    def set_speed(self, fps):
        """The game waits between frames to run at this many frames per second (60 in the game, but it only manages
        about 45). The game logic counts frames and not seconds, so a higher number only makes the same frames come
        faster. Writes one number into the game's memory."""
        self.speed = float(fps)
        self.frame_time = min(self.frame_time, 1 / self.speed)   # a guess until wait_frames has measured it
        self.pm.write_bytes(self.base + SPEED_RVA, struct.pack("<d", self.speed), 8)

    def get_speed(self):
        return struct.unpack("<d", self.pm.read_bytes(self.base + SPEED_RVA, 8))[0]

    def ensure_speed(self):
        """The game sets the speed back to 60 when a new room starts, so check it before every step"""
        if self.speed is not None and self.get_speed() != self.speed:
            self.set_speed(self.speed)

    def pause(self):
        """Freeze the whole game process. Memory can still be read."""
        ctypes.windll.ntdll.NtSuspendProcess(self.pm.process_handle)

    def resume(self):
        ctypes.windll.ntdll.NtResumeProcess(self.pm.process_handle)

    def _window(self):
        if self._hwnd and ctypes.windll.user32.IsWindow(self._hwnd):
            return self._hwnd
        user32 = ctypes.windll.user32
        found = []
        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def callback(window, _):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
            if pid.value == self.pm.process_id:
                name = ctypes.create_unicode_buffer(64)
                user32.GetClassNameW(window, name, 64)
                if name.value == "YYGameMakerYY":   # the game window, not the console
                    found.append(window)
            return True
        user32.EnumWindows(callback, 0)
        self._hwnd = found[0]
        return self._hwnd

    def key_down(self, key):
        user32 = ctypes.windll.user32
        user32.PostMessageW(self._window(), 0x100, key, 1 | (user32.MapVirtualKeyW(key, 0) << 16))   # WM_KEYDOWN

    def key_up(self, key):
        user32 = ctypes.windll.user32
        user32.PostMessageW(self._window(), 0x101, key, 1 | (user32.MapVirtualKeyW(key, 0) << 16) | (0b11 << 30))   # WM_KEYUP

    def tap_key(self, key, hold=0.05):
        self.key_down(key)
        time.sleep(hold)
        self.key_up(key)

    def wait_frames(self, frames, timeout=0.5):
        """Let the (resumed) game run until FRAME went up by `frames`. Returns how many frames really passed.
        The process has to be frozen right after the last frame starts or it runs an extra frame, so the end is spent
        spinning on the counter. Slow games sleep before that, using when the last frame started and how long a frame
        takes. When frames are only a few ms long there is no time to sleep and we just spin."""
        start = last = self.read_global(FRAME)
        begin = first = boundary = time.perf_counter()
        boundaries = 0
        first_value = start
        while True:
            now = time.perf_counter()
            current = self.read_global(FRAME)
            if current is None:              # could not read the counter, try again
                self._global_cache.clear()
                if now - begin > timeout:
                    return 0
                time.sleep(0.001)
                continue
            if current != last:
                if not boundaries:
                    first, first_value = now, current
                last, boundary, boundaries = current, now, boundaries + 1
            elif now - boundary > 0.02:
                # No frame for a while: a room is loading (the frame counter stands still, and the game puts its speed
                # back to 60 for the transition). Set the speed again now, or the whole transition runs at normal
                # speed, about 0.7 s in which every game waits for this one
                self.ensure_speed()
            passed = current - start
            if passed >= frames:
                if current > first_value:    # the time from the first frame start we saw to the last one
                    measured = (now - first) / (current - first_value)
                    self.frame_time = measured if measured < self.frame_time else min(measured, self.frame_time * 1.2)
                return passed
            if now - begin > timeout:
                return passed

            if self.frame_time * (frames - passed) > 0.008:      # slow enough to sleep
                if not boundaries:
                    time.sleep(0.0005)       # we do not know when a frame starts yet, look every 0.5 ms
                else:
                    # the next boundary should come around boundary + frame_time * (frames still to go). Wake up before
                    wake = boundary + (frames - passed) * self.frame_time * 0.85 - 0.004
                    if wake - now > 0.003:
                        time.sleep(wake - now - 0.002)

    def find_stats(self, valid=None):
        """
        valid: a function that gets get_stats() and the address of a candidate and says if it looks like the real thing. The signature
        can also match a stale copy of the block (freed memory, full of garbage), so with this the scan goes on until
        it finds one that passes
        The player stats are GameMaker values (RValue): a double (8 bytes), flags (4 bytes), kind (4 bytes, 0 = real).
        Every value takes 16 bytes. We find them by a signature, the constants around the ammo slot:
        ammo, max ammo (it changes with the gun module, so not a constant), 0.0, gems, gems, 7.0, 0.2. Returns the address of the ammo slot.
        """
        # Scanning for a pattern that starts with "any value" is very slow (40 s), so scan for the two constants
        # that come last (7.0 then 0.2) and check the slot before them (the 0.0) afterwards.
        def value(number): return re.escape(struct.pack("<d", number)) + b".{4}\x00\x00\x00\x00"
        pattern = b"(?s)" + value(7.0) + value(0.2)
        for hit in self.pm.pattern_scan_all(pattern, return_multiple=True):
            ammo = hit - 0x50   # 7.0 is 5 slots after the ammo slot
            try:
                if self.pm.read_bytes(ammo + 0x20, 16)[:8] == struct.pack("<d", 0.0):
                    if valid is None or valid(self.get_stats(ammo), ammo):
                        return ammo
            except Exception:
                pass

    def get_stats(self, stats):
        """
        Offsets from the ammo slot: -0x220 hp, 0x0 ammo, 0x10 max ammo, 0x30 gems,
        0x2d0 number of upgrades, 0x160 ... 0x2a0 one 0/1 flag per upgrade (21 slots, 16 bytes each)
        """
        def read(offset): return struct.unpack("<d", self.pm.read_bytes(stats + offset, 8))[0]
        upgrades = [int(read(0x160 + 16 * i)) for i in range(UPGRADE_SLOTS)]
        return {'hp': read(-0x220), 'ammo': read(0x0), 'max_ammo': read(0x10), 'gems': read(0x30),
                'num_upgrades': read(0x2d0), 'upgrades': upgrades, 'gun': [read(o) for o in GUN_OFFSETS]}

    def get_objects(self, head):
        """
        +0x7C  type_id
        +0xA0  X_Pos
        +0xA4  Y_Pos
        +0x130 next
        """
        objects = []
        instance = self.pm.read_bytes(head, 0x134)
        while True:
            type_id = struct.unpack_from("<i", instance, 0x7C)[0]
            x_pos = struct.unpack_from("<f", instance, 0xA0)[0]
            y_pos = struct.unpack_from("<f", instance, 0xA4)[0]
            next = struct.unpack_from("<I", instance, 0x130)[0]

            objects.append({'type_id': type_id, 'x_pos': x_pos, 'y_pos': y_pos, 'next': next})

            if next == 0:
                return objects

            instance = self.pm.read_bytes(next, 0x134)
