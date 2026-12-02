"""Export the open IDB as a noruma-symbols/1 map for the noruma Debug tool."""
import json

import idaapi
import idautils
import ida_funcs
import ida_nalt


def noruma_export_symbols(path):
    functions = []
    for ea in idautils.Functions():
        f = ida_funcs.get_func(ea)
        functions.append({"start": hex(f.start_ea), "end": hex(f.end_ea), "name": ida_funcs.get_func_name(ea)})
    names = [
        {"ea": hex(ea), "name": name}
        for ea, name in idautils.Names()
        if ida_funcs.get_func(ea) is None
    ]
    doc = {
        "format": "noruma-symbols/1",
        "module": ida_nalt.get_root_filename(),
        "imagebase": hex(idaapi.get_imagebase()),
        "functions": functions,
        "names": names,
    }
    with open(path, "w", encoding="utf-8") as out:
        json.dump(doc, out)
    return {"path": path, "functions": len(functions), "names": len(names)}
