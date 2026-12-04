# Shape-group index (order in groups.pkl) -> class, decided by looking at the drawn symbol.
# "x" = not a device symbol (wire junction, tick, dot, revision bubble, corner...).
# "part:<cls>" = fragment that is merged into a neighbouring <cls> symbol.
# "?" = needs a second look with more examples.
L = {}
def put(cls, *idx):
    for i in idx:
        L[i] = cls

put("x", 0, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 23,
    26, 27, 31, 32, 34, 35, 36, 38, 42, 46, 48, 50, 52, 53, 56, 57, 58, 59, 60, 61, 63, 71, 73,
    77, 83, 90, 91, 97, 98, 99, 103, 104, 105, 106, 111, 114, 123)
put("power_receptacle", 1, 2, 24, 29, 30, 51, 55, 81, 82, 108, 109)
put("circuit_breaker", 7, 15, 66, 72, 74, 84, 88)
put("ground", 8, 20, 22, 37, 47, 49)
put("transformer", 40, 64)
put("part:transformer", 25, 41, 65)
put("terminal_block", 28, 54, 69, 70, 89, 100, 101, 102, 119)
put("contact_no", 33, 44, 45, 62, 79, 80, 92, 113)
put("contact_nc", 87, 124)
put("light", 39, 112, 116)
put("inductor", 43)
put("ethernet_receptacle", 67, 76, 85)
put("pushbutton", 78)
put("part:pushbutton", 68, 110)
put("relay_coil", 86)
put("fuse", 75)
put("overload_relay", 95, 96)
put("motor", 107)
put("limit_switch", 115)
put("solenoid", 117)
put("part:solenoid", 121)
put("surge_suppressor", 122)
put("?", 93, 94, 118, 120)

# ---- shapes 125-299 ----
put("x", 125, 126, 130, 137, 141, 142, 143, 144, 146, 147, 148, 149, 150, 152, 155, 156, 157, 158, 159,
    161, 163, 165, 166, 167, 171, 175, 176, 177, 179, 180, 181, 182, 184, 185, 186, 190, 192, 195, 196,
    197, 198, 199, 203, 211, 212, 213, 215, 217, 219, 224, 227, 230, 233, 234, 239, 240, 242, 245, 246,
    247, 249, 250, 251, 252, 259, 261, 263, 265, 266, 267, 269, 274, 276, 281, 282, 284, 285, 287, 289,
    291, 292, 293, 295, 297, 298)
put("switch", 127)
put("part:motor", 128)
put("ethernet_receptacle", 129, 169, 202, 214, 262, 264)
put("part:relay_coil", 131)
put("transformer", 132, 135, 191)
put("part:transformer", 133, 187, 188, 189, 193, 194)
put("circuit_breaker", 134, 138, 160, 174, 218, 236, 244, 294)
put("terminal_block", 136, 139, 153, 173, 208, 209)
put("part:overload_relay", 140, 205)
put("motor", 145, 204, 210)
put("contact_no", 151, 168, 170, 178, 200, 207, 222, 231, 232, 248, 254, 255, 257, 268, 280, 283)
put("power_receptacle", 154, 201, 220, 223, 228, 229, 237, 238, 253, 258, 260, 286, 296)
put("ground", 162, 164, 183, 235)
put("contact_nc", 216, 226, 243, 256, 271, 277, 288)
put("contact_changeover", 172)
put("motor_protector", 206)
put("fan", 221)
put("part:selector_switch", 225, 272)
put("part:emergency_stop", 241, 275)
put("pushbutton", 270)
put("selector_switch", 273, 290)
put("relay_coil", 278, 279)
put("inductor", 299)

# ---- second look + rare shapes next to a device tag ----
put("x", 93, 94, 118, 120, 432, 436, 473, 487)
put("x", 33, 44)  # wire junction dot + diagonal branch, found on ECS-5120 p9 check
put("contact_no", 305, 361, 462, 490)
put("contact_changeover", 313, 452)
put("circuit_breaker", 346, 349, 355, 385, 386, 428, 501)
put("relay_coil", 377, 378)
put("selector_switch", 401, 437, 438)
put("part:selector_switch", 418, 420)
put("part:emergency_stop", 422, 441)
put("light", 445)
put("overload_relay", 475)
