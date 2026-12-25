"""Optional zero-dependency kittyCart v2 runtime bridge for Basalt (`libkittycart_ffi`).

Inert when `--kittycart-dir` / `--kittycart-overlay` / `--kittycart-feel` are not set.
When enabled, routes requests through the Rust `kittycart_ffi` stack (`PositionMode::PreRope`,
`low_bit_stabilize=True`), preserves Basalt's prompt prefix cache, isolates scoped overlays
across `tenant_key` boundaries, gates Basalt's `experimental_speed_projection` (`cvec=0|1`) on
verified `feel_active && !feel_gated_off`, records JSONL receipts, and serves `/console` +
`/v1/kittycart/*`.
"""
from __future__ import annotations

import ctypes
import glob
import json
import os
import platform
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_MODE = "auto"
CAPABILITIES_PATH = "/v1/kittycart/capabilities"
RECEIPTS_PATH = "/v1/kittycart/receipts"
MAPS_PATH = "/v1/kittycart/maps"
HISTORY_PATH = "/v1/kittycart/history"
LEDGER_PATH = "/v1/kittycart/ledger"
MORNING_REVIEW_PATH = "/v1/kittycart/morning-review"
CARTRIDGES_PATH = "/v1/cartridges"
EXPORT_REGRESSION_PREFIX = "/v1/kittycart/export-regression/"


def _default_lib_candidates() -> List[Path]:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    name = f"libkittycart_ffi.{ext}"
    env_p = os.environ.get("KITTYCART_LIB_PATH", "").strip()
    cands: List[Path] = []
    if env_p:
        p = Path(env_p).expanduser()
        cands.append(p / name if p.is_dir() else p)
    here = Path(__file__).resolve()
    cands.extend([
        here.parents[2] / "kittyCart" / "target" / "release" / name,
        here.parents[1] / "lib" / name,
        Path(f"/opt/kittycart/lib/{name}"),
        Path(f"/usr/local/lib/{name}"),
        Path.home() / ".local" / "lib" / name,
        Path.home() / "Developer" / "kittyCart" / "target" / "release" / name,
        Path.home() / "ip603" / "kittyCart" / "target" / "release" / name,
        Path.home() / "ip604" / "kittyCart" / "target" / "release" / name,
    ])
    return cands


def _find_library() -> Path:
    for cand in _default_lib_candidates():
        if cand.is_file():
            return cand
    searched = ", ".join(str(p) for p in _default_lib_candidates())
    raise FileNotFoundError(f"libkittycart_ffi not found (set KITTYCART_LIB_PATH); searched: {searched}")


def _find_console_html() -> str:
    env_h = os.environ.get("KITTYCART_CONSOLE_HTML", "").strip()
    cands: List[Path] = []
    if env_h:
        cands.append(Path(env_h).expanduser())
    here = Path(__file__).resolve()
    cands.extend([
        here.parents[2] / "kittyCart" / "web" / "kittyCart-Console.html",
        here.parents[1] / "serve" / "web" / "kittyCart-Console.html",
        Path("/opt/kittycart/web/kittyCart-Console.html"),
        Path.home() / "Developer" / "kittyCart" / "web" / "kittyCart-Console.html",
        Path.home() / "ip603" / "kittyCart" / "web" / "kittyCart-Console.html",
        Path.home() / "ip604" / "kittyCart" / "web" / "kittyCart-Console.html",
    ])
    for p in cands:
        if p.is_file():
            return p.read_text(encoding="utf-8")
    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>kittyCart Console</title></head>"
        "<body style='font-family:system-ui;background:#0e1015;color:#eef2ff;padding:24px'>"
        "<h1>kittyCart Console (Basalt)</h1>"
        "<p>Live telemetry endpoints: <code>/v1/kittycart/capabilities</code>, "
        "<code>/v1/kittycart/receipts</code>, <code>/v1/kittycart/maps</code>, <code>/v1/cartridges</code>.</p>"
        "<pre id='out'>Loading...</pre><script>"
        "Promise.all([fetch('/v1/kittycart/capabilities').then(r=>r.json()),"
        "fetch('/v1/kittycart/receipts?limit=25').then(r=>r.json())]).then(([c,r])=>{"
        "document.getElementById('out').textContent=JSON.stringify({capabilities:c,receipts:r},null,2);});"
        "</script></body></html>"
    )


def discover_cartridges(dir_or_paths: Sequence[str | Path] | str | Path) -> List[Path]:
    if isinstance(dir_or_paths, (str, Path)):
        p = Path(dir_or_paths).expanduser()
        if p.is_dir():
            found = sorted(Path(x) for x in glob.glob(str(p / "*.ekcart")))
            if not found:
                raise FileNotFoundError(f"no .ekcart files in {p}")
            return found
        return [p]
    out: List[Path] = []
    for item in dir_or_paths:
        p = Path(item).expanduser()
        if p.is_dir():
            out.extend(sorted(Path(x) for x in glob.glob(str(p / "*.ekcart"))))
        else:
            out.append(p)
    return out


def parse_overlays(specs: Sequence[str]) -> str:
    """Validate repeatable `scope=path` specs and return comma-joined form for `kc_stack_open_v2`."""
    cleaned: List[str] = []
    for raw in specs:
        s = str(raw).strip()
        if not s:
            continue
        if "=" not in s:
            raise ValueError(f"--kittycart-overlay must be SCOPE=PATH (e.g. project:alpha=/path), got {s!r}")
        scope, _, path = s.partition("=")
        scope = scope.strip()
        path_obj = Path(path.strip()).expanduser()
        if not scope or not path_obj.exists():
            raise ValueError(f"--kittycart-overlay path not found for scope {scope!r}: {path_obj}")
        cleaned.append(f"{scope}={path_obj}")
    return ",".join(cleaned)


class _FFIBinding:
    """C ABI binding to `libkittycart_ffi` loaded lazily via `ctypes`."""

    def __init__(self, lib_path: Path):
        self.lib_path = lib_path
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.kc_stack_open_v2.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p,
        ]
        self.lib.kc_stack_open_v2.restype = ctypes.c_void_p

        self.has_v3 = hasattr(self.lib, "kc_stack_open_v3")
        if self.has_v3:
            self.lib.kc_stack_open_v3.argtypes = [
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float,
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p,
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ]
            self.lib.kc_stack_open_v3.restype = ctypes.c_void_p

        self.lib.kc_stack_close.argtypes = [ctypes.c_void_p]
        self.lib.kc_stack_close.restype = None

        self.lib.kc_string_free.argtypes = [ctypes.c_void_p]
        self.lib.kc_string_free.restype = None

        self.lib.kc_stack_route_json.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int32, ctypes.c_float,
        ]
        self.lib.kc_stack_route_json.restype = ctypes.c_void_p

        self.lib.kc_stack_record_receipt_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.kc_stack_record_receipt_json.restype = ctypes.c_int32

        self.lib.kc_stack_get_receipt_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.kc_stack_get_receipt_json.restype = ctypes.c_void_p

        self.has_scoped_receipt = hasattr(self.lib, "kc_stack_get_receipt_scoped_json")
        if self.has_scoped_receipt:
            self.lib.kc_stack_get_receipt_scoped_json.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ]
            self.lib.kc_stack_get_receipt_scoped_json.restype = ctypes.c_void_p

        self.has_history = hasattr(self.lib, "kc_stack_history_json")
        if self.has_history:
            self.lib.kc_stack_history_json.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ]
            self.lib.kc_stack_history_json.restype = ctypes.c_void_p

        self.has_ledger = hasattr(self.lib, "kc_stack_ledger_json")
        if self.has_ledger:
            self.lib.kc_stack_ledger_json.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
            ]
            self.lib.kc_stack_ledger_json.restype = ctypes.c_void_p

        self.has_morning_review = hasattr(self.lib, "kc_stack_morning_review_json")
        if self.has_morning_review:
            self.lib.kc_stack_morning_review_json.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p,
            ]
            self.lib.kc_stack_morning_review_json.restype = ctypes.c_void_p

        self.lib.kc_stack_recent_receipts_json.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p]
        self.lib.kc_stack_recent_receipts_json.restype = ctypes.c_void_p

        self.lib.kc_stack_capabilities_json.argtypes = [ctypes.c_void_p]
        self.lib.kc_stack_capabilities_json.restype = ctypes.c_void_p

        self.lib.kc_stack_maps_json.argtypes = [ctypes.c_void_p]
        self.lib.kc_stack_maps_json.restype = ctypes.c_void_p

        self.lib.kc_stack_info_json.argtypes = [ctypes.c_void_p]
        self.lib.kc_stack_info_json.restype = ctypes.c_void_p

    def take_json(self, ptr: Any) -> Any:
        if not ptr:
            return None
        try:
            raw = ctypes.cast(ptr, ctypes.c_char_p).value
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))
        finally:
            self.lib.kc_string_free(ptr)


def _extract_user_text(messages: Sequence[Dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") in ("text", "input_text", None):
                    t = p.get("text")
                    if isinstance(t, str):
                        parts.append(t)
            if parts:
                return " ".join(parts)
    return ""


_VOLATILE_TAG_PATTERNS = tuple(
    re.compile(rf"<{tag}\b[^>]*>.*?</{tag}>\s*", re.IGNORECASE | re.DOTALL)
    for tag in (
        "kittycart_verified_reference",
        "kittycart_private_overlay",
        "kittycart_active_feel",
        "kittycart_fetched_cards",
        "kittycart_guided_lookup",
    )
)
_REF_FOOTER_RE = re.compile(
    r"The top matching Type-1 records from any subsystem map above are already attached inside "
    r"<kittycart_verified_reference>.*?explicitly provided in the request\.\s*",
    re.IGNORECASE | re.DOTALL,
)


def _strip_prior_turn_kittycart_tags(text: str) -> str:
    if "<kittycart_" not in text:
        return text
    out = text
    for pat in _VOLATILE_TAG_PATTERNS:
        out = pat.sub("", out)
    out = _REF_FOOTER_RE.sub("", out)
    return out.lstrip("\r\n")


def inject_split_context_into_messages(
    messages: List[Dict[str, Any]],
    system_prefix_block: str,
    turn_context_block: str,
    legacy_context_block: str = "",
) -> None:
    """Engine-agnostic split-turn injector preserving caller system prompt + Type-2 Map prefix at message 0.

    1. Strips stale echoed volatile kittyCart blocks from prior user turns.
    2. Appends immutable `system_prefix_block` (Type-2 Map / Personal prefix) AFTER caller's `system`
       prompt (preserving `TextParts`) so shared root/prefix KV checkpoints survive across different
       questions in the same domain.
    3. Prepends volatile `turn_context_block` (Type-1 cards / Type-3 feel / private overlay) onto the
       latest `user` turn strictly after the system/prefix boundary.
    """
    sys_blk = (system_prefix_block or "").strip()
    turn_blk = (turn_context_block or "").strip()
    if not sys_blk and not turn_blk:
        inject_context_into_messages(messages, legacy_context_block)
        return

    # 1. Strip echoed volatile tags from prior user turns
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(user_indices) > 1:
        for idx in user_indices[:-1]:
            c = messages[idx].get("content")
            if isinstance(c, str) and "<kittycart_" in c:
                messages[idx]["content"] = _strip_prior_turn_kittycart_tags(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get("text"), str) and "<kittycart_" in part["text"]:
                        part["text"] = _strip_prior_turn_kittycart_tags(part["text"])

    # 2. Append immutable system_prefix_block AFTER caller system prompt (preserving TextParts)
    if sys_blk:
        if messages and messages[0].get("role") == "system":
            existing = messages[0].get("content")
            if existing is None or existing == "":
                messages[0]["content"] = sys_blk
            elif isinstance(existing, str):
                if sys_blk not in existing:
                    sep = "" if existing.endswith("\n") else "\n\n"
                    parts = getattr(existing, "parts", None)
                    if parts:
                        try:
                            from serve.frontend import TextParts
                            messages[0]["content"] = TextParts([*parts, sep + sys_blk])
                        except Exception:
                            messages[0]["content"] = existing + sep + sys_blk
                    else:
                        messages[0]["content"] = existing + sep + sys_blk
            elif isinstance(existing, list):
                already = any(
                    isinstance(p, dict) and isinstance(p.get("text"), str) and sys_blk in p["text"]
                    for p in existing
                )
                if not already:
                    existing.append({"type": "text", "text": "\n\n" + sys_blk})
        else:
            messages.insert(0, {"role": "system", "content": sys_blk})

    # 3. Prepend volatile turn_context_block onto the latest user turn
    if turn_blk:
        active_user_idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), None)
        if active_user_idx is not None:
            existing = messages[active_user_idx].get("content")
            if existing is None or existing == "":
                messages[active_user_idx]["content"] = turn_blk
            elif isinstance(existing, str):
                clean = _strip_prior_turn_kittycart_tags(existing)
                parts = getattr(existing, "parts", None)
                if parts and "<kittycart_" not in existing:
                    try:
                        from serve.frontend import TextParts
                        messages[active_user_idx]["content"] = TextParts([turn_blk + "\n\n", *parts])
                    except Exception:
                        messages[active_user_idx]["content"] = f"{turn_blk}\n\n{clean}" if clean else turn_blk
                else:
                    messages[active_user_idx]["content"] = f"{turn_blk}\n\n{clean}" if clean else turn_blk
            elif isinstance(existing, list):
                existing.insert(0, {"type": "text", "text": turn_blk + "\n\n"})
        else:
            inject_context_into_messages(messages, turn_blk)


def inject_context_into_messages(messages: List[Dict[str, Any]], block: str) -> None:
    """Inject `[Type 2 Map] + [Public Type 1] + [<kittycart_private_overlay>]` cleanly at message 0.

    When message 0 is already a system message, appending `block` AFTER caller's system prompt
    keeps caller's leading prefix tokens intact while placing public maps ahead of private overlays.
    """
    if not block:
        return
    if messages and messages[0].get("role") == "system":
        existing = messages[0].get("content")
        if existing is None or existing == "":
            messages[0]["content"] = block
        elif isinstance(existing, str):
            sep = "" if existing.endswith("\n") else "\n\n"
            merged = existing + sep + block
            parts = getattr(existing, "parts", None)
            if parts:
                try:
                    from serve.frontend import TextParts
                    messages[0]["content"] = TextParts([*parts, sep + block])
                    return
                except Exception:
                    pass
            messages[0]["content"] = merged
        elif isinstance(existing, list):
            existing.append({"type": "text", "text": "\n\n" + block})
    else:
        messages.insert(0, {"role": "system", "content": block})


class KittyCartAdapter:
    """In-process Basalt adapter wrapping `libkittycart_ffi` (`engine_id='basalt'`)."""

    def __init__(
        self,
        *,
        cartridge_dir: str = "",
        overlays: Sequence[str] = (),
        feel_path: str = "",
        default_mode: str = DEFAULT_MODE,
        receipt_jsonl: str = "",
        cvec_enabled: bool = True,
        ekkv_path: str = "",
        top_m_total: int = 5,
        lock_scope: str = "",
        overlay_state_dir: str = "",
        ledger_dir: str = "",
        lib_path: Optional[Path] = None,
    ) -> None:
        resolved_lib = lib_path or _find_library()
        self._ffi = _FFIBinding(resolved_lib)
        carts = discover_cartridges(cartridge_dir) if cartridge_dir else []
        if not carts and not overlays:
            raise ValueError("kittyCart requires --kittycart-dir and/or --kittycart-overlay when enabled")
        carts_csv = ",".join(str(p) for p in carts)
        overlays_csv = parse_overlays(overlays) if overlays else ""
        feel_s = str(Path(feel_path).expanduser()) if feel_path else ""
        receipt_s = str(Path(receipt_jsonl).expanduser()) if receipt_jsonl else ""
        ekkv_s = str(Path(ekkv_path).expanduser()) if ekkv_path else ""
        lock_s = (lock_scope or os.environ.get("KITTYCART_LOCK_SCOPE", "")).strip()
        ov_state_raw = (overlay_state_dir or os.environ.get("KITTYCART_OVERLAY_STATE_DIR", "")).strip()
        ov_state_s = str(Path(ov_state_raw).expanduser()) if ov_state_raw else ""
        ledger_raw = (ledger_dir or os.environ.get("KITTYCART_LEDGER_DIR", "")).strip()
        ledger_s = str(Path(ledger_raw).expanduser()) if ledger_raw else ""

        self.cvec_enabled = bool(cvec_enabled)
        self.default_mode = default_mode or DEFAULT_MODE
        self.lock_scope = lock_s or None
        self._console_html = _find_console_html()
        if self._ffi.has_v3:
            self._handle = self._ffi.lib.kc_stack_open_v3(
                carts_csv.encode("utf-8"),
                overlays_csv.encode("utf-8") if overlays_csv else None,
                feel_s.encode("utf-8") if feel_s else None,
                ctypes.c_float(1.0),
                ekkv_s.encode("utf-8") if ekkv_s else None,
                self.default_mode.encode("utf-8"),
                ctypes.c_uint32(int(top_m_total)),
                b"basalt",
                receipt_s.encode("utf-8") if receipt_s else None,
                lock_s.encode("utf-8") if lock_s else None,
                ov_state_s.encode("utf-8") if ov_state_s else None,
                ledger_s.encode("utf-8") if ledger_s else None,
            )
        else:
            self._handle = self._ffi.lib.kc_stack_open_v2(
                carts_csv.encode("utf-8"),
                overlays_csv.encode("utf-8") if overlays_csv else None,
                feel_s.encode("utf-8") if feel_s else None,
                ctypes.c_float(1.0),
                ekkv_s.encode("utf-8") if ekkv_s else None,
                self.default_mode.encode("utf-8"),
                ctypes.c_uint32(int(top_m_total)),
                b"basalt",
                receipt_s.encode("utf-8") if receipt_s else None,
            )
        if not self._handle:
            raise RuntimeError(
                f"kc_stack_open failed (carts={carts_csv!r}, overlays={overlays_csv!r}, feel={feel_s!r})"
            )
        caps = self.capabilities().get("capabilities") or {}
        self._position_mode = str(caps.get("position_mode") or "single_prefix_only")

    @classmethod
    def from_args(cls, a: Any) -> Optional["KittyCartAdapter"]:
        kdir = str(getattr(a, "kittycart_dir", "") or "").strip()
        overlays = list(getattr(a, "kittycart_overlay", None) or ())
        feel = str(getattr(a, "kittycart_feel", "") or "").strip()
        if not kdir and not overlays:
            if feel:
                raise ValueError("--kittycart-feel requires --kittycart-dir or --kittycart-overlay")
            return None
        cvec_raw = getattr(a, "kittycart_cvec", "on")
        cvec_on = cvec_raw if isinstance(cvec_raw, bool) else str(cvec_raw).strip().lower() not in ("off", "false", "0")
        return cls(
            cartridge_dir=kdir,
            overlays=overlays,
            feel_path=feel,
            default_mode=str(getattr(a, "kittycart_mode", DEFAULT_MODE) or DEFAULT_MODE),
            receipt_jsonl=str(getattr(a, "kittycart_receipt_jsonl", "") or "").strip(),
            cvec_enabled=cvec_on,
            lock_scope=str(getattr(a, "kittycart_lock_scope", "") or "").strip(),
            overlay_state_dir=str(getattr(a, "kittycart_overlay_state_dir", "") or "").strip(),
            ledger_dir=str(getattr(a, "kittycart_ledger_dir", "") or "").strip(),
        )

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._ffi.lib.kc_stack_close(h)
            self._handle = None

    def capabilities(self) -> Dict[str, Any]:
        return self._ffi.take_json(self._ffi.lib.kc_stack_capabilities_json(self._handle)) or {}

    def info(self) -> Dict[str, Any]:
        return self._ffi.take_json(self._ffi.lib.kc_stack_info_json(self._handle)) or {}

    def maps(self) -> List[Dict[str, Any]]:
        out = self._ffi.take_json(self._ffi.lib.kc_stack_maps_json(self._handle))
        return out if isinstance(out, list) else []

    def console_html(self) -> str:
        return self._console_html

    def get_receipt(self, receipt_id: str, *, scope: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if self._ffi.has_scoped_receipt:
            sc_b = scope.strip().encode("utf-8") if scope and scope.strip() else None
            return self._ffi.take_json(
                self._ffi.lib.kc_stack_get_receipt_scoped_json(
                    self._handle, receipt_id.encode("utf-8"), sc_b
                )
            )
        return self._ffi.take_json(
            self._ffi.lib.kc_stack_get_receipt_json(self._handle, receipt_id.encode("utf-8"))
        )

    def recent_receipts(self, limit: int = 50, scope: Optional[str] = None) -> List[Dict[str, Any]]:
        lim = max(1, min(int(limit), 500))
        scope_b = scope.strip().encode("utf-8") if scope and scope.strip() else None
        out = self._ffi.take_json(self._ffi.lib.kc_stack_recent_receipts_json(self._handle, lim, scope_b))
        return out if isinstance(out, list) else []

    def history(self, scope: Optional[str] = None, record_id: Optional[str] = None) -> Dict[str, Any]:
        if not self._ffi.has_history:
            return {"scope": self.lock_scope or (scope or "public"), "records": []}
        sc_b = scope.strip().encode("utf-8") if scope and scope.strip() else None
        rid_b = record_id.strip().encode("utf-8") if record_id and record_id.strip() else None
        out = self._ffi.take_json(self._ffi.lib.kc_stack_history_json(self._handle, sc_b, rid_b))
        return out if isinstance(out, dict) else {"scope": scope or "public", "records": []}

    def ledger(self, scope: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
        if not self._ffi.has_ledger:
            return {"scope": self.lock_scope or (scope or "public"), "events": []}
        lim = max(1, min(int(limit), 500))
        sc_b = scope.strip().encode("utf-8") if scope and scope.strip() else None
        out = self._ffi.take_json(self._ffi.lib.kc_stack_ledger_json(self._handle, sc_b, lim))
        return out if isinstance(out, dict) else {"scope": scope or "public", "events": []}

    def morning_review(self, scope: Optional[str] = None) -> Dict[str, Any]:
        eff = self.lock_scope or (scope.strip() if scope and scope.strip() else "public")
        if self.lock_scope and scope and scope.strip() and scope.strip().lower() != self.lock_scope.lower():
            return {"schema": "kittycart-morning-review-v1", "scope": self.lock_scope, "read_only": True, "error": "scope_denied"}
        if self._ffi.has_morning_review:
            sc_b = scope.strip().encode("utf-8") if scope and scope.strip() else None
            out = self._ffi.take_json(self._ffi.lib.kc_stack_morning_review_json(self._handle, sc_b))
            if isinstance(out, dict):
                return out
        return {
            "schema": "kittycart-morning-review-v1",
            "scope": eff,
            "read_only": True,
            "zero_promotions_valid": True,
            "personal_working_set": {"status": "zero_promotions", "promoted_ids": [], "demoted_ids": [], "rejected_candidates": [], "derived_mib": 0.0, "rollback_generation": 0},
            "live_observations": {"source": "live_observation", "measured_requests": 0, "warm_time_saved_ms": None, "p95_ttft_ms": None, "failed_checks": []},
            "replay_estimates": {"source": "replay_estimate", "available": False},
            "weekly_behaviour_candidate": {"source": "isolated_weekly_candidate", "available": False, "activated_live": False, "architect_kitty_fixed": True},
        }

    def export_regression(
        self,
        receipt_id: str,
        question: Optional[str] = None,
        *,
        scope: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        rcpt = self.get_receipt(receipt_id, scope=scope)
        if rcpt is None:
            return None
        mode = rcpt.get("effective_mode") or rcpt.get("mode") or self.default_mode
        return {
            "schema": "kittycart-regression-v1",
            "origin": "delivery_receipt_unverified",
            "verified_for_learning": False,
            "id": f"REG-{rcpt.get('receipt_id', receipt_id)}",
            "task_id": rcpt.get("task_id"),
            "bucket": "console_export",
            "scope": rcpt.get("scope", "public"),
            "mode": mode,
            "expected_map": rcpt.get("map_id"),
            "expected_cards": list(rcpt.get("delivered_cards") or []),
            "forbidden_bleed": [],
            "question": question or "Regression prompt imported from Basalt kittyCart runtime receipt.",
        }

    def route_prompt(
        self,
        prompt: str,
        *,
        scope: str = "public",
        mode: Optional[str] = None,
        strict_request: bool = False,
        feel_intensity: float = -1.0,
    ) -> Dict[str, Any]:
        mode_b = mode.strip().encode("utf-8") if isinstance(mode, str) and mode.strip() else None
        scope_b = (scope or "public").strip().encode("utf-8")
        res = self._ffi.take_json(
            self._ffi.lib.kc_stack_route_json(
                self._handle,
                (prompt or "").encode("utf-8"),
                mode_b,
                scope_b,
                None,
                ctypes.c_uint32(0),
                1 if strict_request else 0,
                ctypes.c_float(feel_intensity),
            )
        )
        return res or {}

    def route_messages(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        scope: str = "public",
        mode: Optional[str] = None,
        strict_request: bool = False,
        feel_intensity: float = -1.0,
    ) -> Dict[str, Any]:
        prompt = _extract_user_text(messages)
        return self.route_prompt(
            prompt, scope=scope, mode=mode, strict_request=strict_request, feel_intensity=feel_intensity
        )

    @staticmethod
    def headers_for(dec: Dict[str, Any]) -> Dict[str, str]:
        if not dec:
            return {}
        h = {
            "X-KittyCart-Receipt-Id": str(dec.get("receipt_id") or ""),
            "X-KittyCart-Mode": str(dec.get("mode") or ""),
            "X-KittyCart-Effective-Mode": str(dec.get("effective_mode") or ""),
            "X-KittyCart-Scope": str(dec.get("scope") or "public"),
            "X-KittyCart-Tenant-Key": str(dec.get("tenant_key") or "public"),
            "X-KittyCart-Overlay-Gen": str(int(dec.get("overlay_generation") or 0)),
            "X-KittyCart-Revocation-Epoch": str(int(dec.get("revocation_epoch") or 0)),
            "X-KittyCart-Feel-Active": "true" if dec.get("feel_active") else "false",
            "X-KittyCart-Feel-Gated-Off": "true" if dec.get("feel_gated_off") else "false",
            "X-KittyCart-Scope-Filtered": str(int(dec.get("scope_filtered_count") or 0)),
        }
        if dec.get("map_id"):
            h["X-KittyCart-Map-Id"] = str(dec["map_id"])
        return h

    @staticmethod
    def _coerce_num(val: Any) -> Optional[float]:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        return None

    def record_completion(
        self,
        dec: Dict[str, Any],
        hist_row: Optional[Dict[str, Any]],
        started_at: float,
        *,
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        projection_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not dec:
            return
        hist = hist_row or {}
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        prefill = int(hist.get("prompt_tokens") or 0)
        has_reused = "reused" in hist and hist.get("reused") is not None
        cached = int(hist.get("reused") or 0)
        completion = int(hist.get("output_tokens") or 0)
        raw_pm = self._coerce_num(hist.get("prompt_ms"))
        measured_prefill_ms = round(raw_pm, 2) if raw_pm is not None else None
        raw_ttft_ms = self._coerce_num(hist.get("ttft_ms"))
        if raw_ttft_ms is not None:
            ttft_ms = round(raw_ttft_ms, 3)
        else:
            raw_ttft_s = self._coerce_num(hist.get("ttft_s"))
            ttft_ms = round(raw_ttft_s * 1000.0, 3) if raw_ttft_s is not None else None
        raw_arrival = self._coerce_num(hist.get("ttft_from_arrival_ms"))
        ttft_from_arrival_ms = round(raw_arrival, 3) if raw_arrival is not None else None
        raw_fv = self._coerce_num(hist.get("first_visible_ms"))
        first_visible_ms = round(raw_fv, 3) if raw_fv is not None else None
        raw_ftool = self._coerce_num(hist.get("first_tool_ms"))
        first_tool_ms = round(raw_ftool, 3) if raw_ftool is not None else None
        raw_q = self._coerce_num(hist.get("queue_ms"))
        queue_ms = round(raw_q, 3) if raw_q is not None else None
        ssd_share = self._coerce_num(hist.get("ssd_share"))
        pcie_share = self._coerce_num(hist.get("pcie_share"))
        hit_rate = self._coerce_num(hist.get("hit_rate"))
        pm_dict = dict(projection_meta) if isinstance(projection_meta, dict) else None
        projection_applied = (
            bool(pm_dict.get("projection_applied"))
            if pm_dict is not None and pm_dict.get("projection_applied") is not None
            else None
        )
        projection_source = str(pm_dict["projection_source"]) if pm_dict and pm_dict.get("projection_source") else None
        card_versions: Dict[str, str] = {}
        for h in dec.get("hits") or []:
            rid = h.get("record_id")
            fver = h.get("fact_version")
            if rid and fver:
                card_versions[str(rid)] = str(fver)
        rcpt = {
            "receipt_id": dec.get("receipt_id") or "",
            "timestamp_unix_ms": int(time.time() * 1000),
            "revision": dec.get("revision") or "",
            "scope": dec.get("scope") or "public",
            "tenant_key": dec.get("tenant_key") or "public",
            "task_id": task_id,
            "session_id": session_id,
            "server_request_id": hist.get("server_request_id"),
            "finish": hist.get("finish"),
            "engine_id": "basalt",
            "model_id": (pm_dict.get("requested_model") if pm_dict else None) or hist.get("model"),
            "capabilities_mode": self._position_mode,
            "mode": dec.get("mode") or self.default_mode,
            "effective_mode": dec.get("effective_mode") or self.default_mode,
            "route_mode": dec.get("route_mode") or "",
            "map_id": dec.get("map_id"),
            "delivered_cards": [h.get("record_id") for h in (dec.get("hits") or []) if h.get("record_id")],
            "card_versions": card_versions,
            "overlay_generation": int(dec.get("overlay_generation") or 0),
            "revocation_epoch": int(dec.get("revocation_epoch") or 0),
            "rejected_alternatives": dec.get("rejected_alternatives") or [],
            "filter_reasons": dec.get("filter_reasons") or [],
            "private_overlay_hits": int(dec.get("private_overlay_hits") or 0),
            "scope_filtered_count": int(dec.get("scope_filtered_count") or 0),
            "fuzzy_snaps": dec.get("fuzzy_snaps") or [],
            "feel_active": bool(dec.get("feel_active")),
            "feel_gated_off": bool(dec.get("feel_gated_off")),
            "feel_tier": dec.get("feel_tier") or "off",
            "router_us": int(dec.get("router_microseconds") or 0),
            "nvme_read_us": int(dec.get("io_microseconds") or 0),
            "prefill_tokens": prefill,
            "prefix_cached_tokens": cached,
            "completion_tokens": completion,
            "first_server_tok_ms": float(ttft_ms) if ttft_ms is not None else 0.0,
            "first_visible_tok_ms": float(first_visible_ms) if first_visible_ms is not None else 0.0,
            "measured_prefill_ms": measured_prefill_ms,
            "ttft_ms": ttft_ms,
            "ttft_from_arrival_ms": ttft_from_arrival_ms,
            "first_visible_ms": first_visible_ms,
            "first_tool_ms": first_tool_ms,
            "queue_ms": queue_ms,
            "ssd_share": round(ssd_share, 4) if ssd_share is not None else None,
            "pcie_share": round(pcie_share, 4) if pcie_share is not None else None,
            "hit_rate": round(hit_rate, 4) if hit_rate is not None else None,
            "projection_applied": projection_applied,
            "projection_source": projection_source,
            "projection_meta": pm_dict,
            "completion_ms": elapsed_ms,
            "metric_availability": {
                "prefill_ms": measured_prefill_ms is not None,
                "ttft_ms": ttft_ms is not None,
                "first_visible_ms": first_visible_ms is not None,
                "first_tool_ms": first_tool_ms is not None,
                "completion_ms": True,
                "cached_tokens": has_reused,
                "ssd_share": ssd_share is not None,
            },
            "total_ms": elapsed_ms,
        }
        payload = json.dumps(rcpt, ensure_ascii=False).encode("utf-8")
        self._ffi.lib.kc_stack_record_receipt_json(self._handle, payload)
