"""Tests for Basalt's optional `kittyCart` v2 adapter (`serve/kittycart_adapter.py`)."""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.kittycart_adapter import KittyCartAdapter, _find_library  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

KITTYCART_ROOT = ROOT.parent / "kittyCart"
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


def _has_ffi() -> bool:
    try:
        _find_library()
        return (KITTYCART_ROOT / "src").is_dir() and (KITTYCART_ROOT / "scripts").is_dir()
    except FileNotFoundError:
        return False


def _post_json(url: str, body: dict, headers: dict | None = None) -> tuple[int, dict, dict]:
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=h, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, {k.lower(): v for k, v in r.headers.items()}, json.loads(r.read().decode("utf-8"))


def _get(url: str) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        body = e.read()
        e.close()
        return e.code, body


class DisabledKittyCartTests(unittest.TestCase):
    """When `--kittycart-*` flags are unset, Basalt behavior and endpoints remain inert."""

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok", max_context=4096)
        self.httpd = serve(Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE)), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_disabled_by_default_has_zero_kittycart_headers(self):
        st, hdrs, body = _post_json(
            self.base + "/v1/chat/completions",
            {"model": "basalt", "max_tokens": 4, "temperature": 0, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st, 200)
        self.assertIn("choices", body)
        self.assertFalse(any(k.startswith("x-kittycart-") for k in hdrs), hdrs)

        st_cap, raw_cap = _get(self.base + "/v1/kittycart/capabilities")
        self.assertEqual(st_cap, 200)
        self.assertFalse(json.loads(raw_cap.decode())["enabled"])


@unittest.skipUnless(_has_ffi(), "libkittycart_ffi or sibling kittyCart repo not built")
class EnabledKittyCartTests(unittest.TestCase):
    """End-to-end Basalt + Rust `libkittycart_ffi`: PreRope, overlays, cvec gating, telemetry."""

    @classmethod
    def setUpClass(cls):
        for p in (KITTYCART_ROOT / "src", KITTYCART_ROOT / "scripts"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from build_v2_maps_and_facets import write_ekcart02
        from kittycart.container import CartridgeType
        from kittycart.tokenizer import CanonicalLexicalTokenizer

        cls._tmp = tempfile.TemporaryDirectory()
        d = Path(cls._tmp.name)
        cls.pub_dir = d / "pub"
        cls.pub_dir.mkdir()
        tok = CanonicalLexicalTokenizer()

        def make_pack(out_dir: Path, slug: str, rec_id: str, title: str, doc: str, trigger: str, scope: str = "public") -> Path:
            src = {
                "schema": "kittycart-source-v2",
                "cartridge_type": CartridgeType.FACTS_RAG.value,
                "knowledge": {
                    "id": f"ai.abliter8.kittycart.basalt-{slug}",
                    "slug": slug,
                    "name": slug,
                    "revision": "1.0.0",
                    "revision_seq": 1,
                    "valid_from_date": "2026-12-23",
                    "version": "1.0.0",
                    "runtime_hints": [slug],
                },
                "style": {"anti_caricature": [], "exemplars": []},
                "records": [{"id": rec_id, "title": title, "doc": doc, "triggers": [trigger, f"--{trigger}"]}],
                "revocations": [],
            }
            rec_facets = [{
                "record_id": rec_id,
                "title": title,
                "summary": doc[:80],
                "body": doc,
                "triggers": [trigger, f"--{trigger}"],
                "flags": [f"--{trigger}"],
                "entities": [],
                "apis": [],
                "engines": [],
                "cartridge": slug,
                "subsystem": f"{slug}-core",
                "scope": scope,
                "fact_version": f"{slug}-v1",
            }]
            subsystem_maps = [{
                "map_id": f"map-{slug}",
                "cartridge_slug": slug,
                "title": f"{slug} Map",
                "runtime_family": "universal",
                "card_ids": [rec_id],
                "map_text": f"Subsystem summary for {slug}. Check -> {rec_id}.",
                "est_tokens": 18,
                "anti_gist_clean": True,
            }]
            out = out_dir / f"{slug}.ekcart"
            write_ekcart02(src, out, rec_facets, subsystem_maps, tok)
            return out

        make_pack(cls.pub_dir, "engineKitty", "EK-01", "Basalt mmap tuning", "BASALT_PUBLIC_FACT_42 uses --mmap-experts", "basalt-mmap")
        real_feel = KITTYCART_ROOT / "build" / "v2-cartridges" / "architectKitty.ekcart"
        cls.feel_path = str(real_feel) if real_feel.is_file() else ""
        cls.alpha_path = make_pack(d, "alpha", "PA-01", "Alpha deploy key", "ALPHA_BASALT_SECRET_77 lives in alpha", "alpha-deploy", scope="project:alpha")
        cls.beta_path = make_pack(d, "beta", "PB-01", "Beta deploy key", "BETA_BASALT_SECRET_88 lives in beta", "beta-deploy", scope="project:beta")
        cls.receipt_path = d / "basalt_receipts.jsonl"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "Answer cleanly.", max_context=8192)
        self.engine.spawn = ("basalt", ["--ablate", "/tmp/edit.safetensors", "--ablate-mode", "request"], None, None, None)
        self.adapter = KittyCartAdapter(
            cartridge_dir=str(self.pub_dir),
            overlays=[f"project:alpha={self.alpha_path}", f"project:beta={self.beta_path}"],
            feel_path=str(self.feel_path),
            default_mode="auto",
            receipt_jsonl=str(self.receipt_path),
            cvec_enabled=True,
        )
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.httpd.router.shared.kittycart = self.adapter
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.adapter.close()

    def test_autoroute_cvec_gating_zero_leaks_and_console_endpoints(self):
        # 1. Capabilities reflect Basalt PreRope + low_bit_stabilize
        st_cap, raw_cap = _get(self.base + "/v1/kittycart/capabilities")
        self.assertEqual(st_cap, 200)
        caps = json.loads(raw_cap.decode())
        self.assertTrue(caps["enabled"])
        self.assertEqual(caps["capabilities"]["engine_id"], "basalt")
        self.assertEqual(caps["capabilities"]["position_mode"], "single_prefix_only")
        self.assertTrue(caps["capabilities"]["low_bit_stabilize"])

        # 2. In-domain Type-1 + Type-3 -> cvec=1 & caller system prompt preserved
        self.engine.requests.clear()
        st, hdrs, _ = _post_json(
            self.base + "/v1/chat/completions",
            {
                "model": "basalt",
                "max_tokens": 16,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "CALLER_SYS_MARKER"},
                    {"role": "user", "content": "Check --basalt-mmap for serving truth on cluster engine"},
                ],
            },
        )
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("x-kittycart-scope"), "public")
        if self.feel_path:
            self.assertEqual(hdrs.get("x-kittycart-feel-active"), "true")
            self.assertIn(" cvec=1", ProcessEngine.sampling_keys(self.engine.requests[0][1]))
        rendered_prompt = self.svc.tok.decode(self.engine.requests[0][0])
        self.assertIn("CALLER_SYS_MARKER", rendered_prompt)
        self.assertLess(rendered_prompt.index("CALLER_SYS_MARKER"), rendered_prompt.index("BASALT_PUBLIC_FACT_42"))
        rid_in = hdrs["x-kittycart-receipt-id"]

        # 3. Off-domain request -> feel gated off -> cvec=0 (exact off-domain parity)
        self.engine.requests.clear()
        st_off, hdrs_off, _ = _post_json(
            self.base + "/v1/chat/completions",
            {
                "model": "basalt",
                "max_tokens": 16,
                "temperature": 0,
                "messages": [{"role": "user", "content": "Bake a sourdough croissant recipe step by step"}],
            },
        )
        self.assertEqual(st_off, 200)
        self.assertEqual(hdrs_off.get("x-kittycart-feel-active"), "false")
        self.assertEqual(hdrs_off.get("x-kittycart-feel-gated-off"), "true")
        self.assertIn(" cvec=0", ProcessEngine.sampling_keys(self.engine.requests[0][1]))

        # 4. Scoped overlay isolation across project:alpha and project:beta
        self.engine.requests.clear()
        st_a, hdrs_a, _ = _post_json(
            self.base + "/v1/chat/completions",
            {"model": "basalt", "max_tokens": 16, "temperature": 0, "messages": [{"role": "user", "content": "Run --alpha-deploy now"}]},
            headers={"X-KittyCart-Scope": "project:alpha"},
        )
        self.assertEqual(st_a, 200)
        self.assertEqual(hdrs_a.get("x-kittycart-tenant-key"), "scope:project:alpha:g0:r0")
        self.assertIn("ALPHA_BASALT_SECRET_77", self.svc.tok.decode(self.engine.requests[0][0]))

        self.engine.requests.clear()
        st_b, hdrs_b, _ = _post_json(
            self.base + "/v1/chat/completions",
            {"model": "basalt", "max_tokens": 16, "temperature": 0, "messages": [{"role": "user", "content": "Run --alpha-deploy now"}]},
            headers={"X-KittyCart-Scope": "project:beta"},
        )
        self.assertEqual(st_b, 200)
        self.assertEqual(hdrs_b.get("x-kittycart-tenant-key"), "scope:project:beta:g0:r0")
        prompt_b = self.svc.tok.decode(self.engine.requests[0][0])
        self.assertNotIn("ALPHA_BASALT_SECRET_77", prompt_b)
        self.assertGreaterEqual(int(hdrs_b.get("x-kittycart-scope-filtered", "0")), 1)

        # 5. Responses API + Anthropic Messages API work cleanly with kittycart_scope body field
        st_resp, hdrs_resp, _ = _post_json(
            self.base + "/v1/responses",
            {"model": "basalt", "kittycart_scope": "project:beta", "input": "Run --beta-deploy"},
        )
        self.assertEqual(st_resp, 200)
        self.assertEqual(hdrs_resp.get("x-kittycart-scope"), "project:beta")

        st_ant, hdrs_ant, _ = _post_json(
            self.base + "/v1/messages",
            {"model": "basalt", "max_tokens": 16, "kittycart_scope": "project:alpha",
             "messages": [{"role": "user", "content": "Run --alpha-deploy"}]},
        )
        self.assertEqual(st_ant, 200)
        self.assertEqual(hdrs_ant.get("x-kittycart-scope"), "project:alpha")

        # 6. /console, /v1/kittycart/receipts?scope=, /v1/kittycart/export-regression/{id}
        st_con, raw_con = _get(self.base + "/console")
        self.assertEqual(st_con, 200)
        self.assertIn(b"kittyCart", raw_con)

        st_ra, raw_ra = _get(self.base + "/v1/kittycart/receipts?scope=project:alpha")
        self.assertEqual(st_ra, 200)
        rows_ra = json.loads(raw_ra.decode())
        self.assertTrue(rows_ra)
        self.assertTrue(all(r["scope"] in ("public", "project:alpha") for r in rows_ra))
        self.assertTrue(any(r["scope"] == "project:alpha" for r in rows_ra))
        self.assertFalse(any(r["scope"] == "project:beta" for r in rows_ra))
        self.assertTrue(self.receipt_path.is_file())

        st_exp, _, fx = _post_json(self.base + f"/v1/kittycart/export-regression/{rid_in}", {})
        self.assertEqual(st_exp, 200)
        self.assertEqual(fx["schema"], "kittycart-regression-v1")
        self.assertEqual(fx["origin"], "delivery_receipt_unverified")
        self.assertIs(fx["verified_for_learning"], False)

        # 7. IP-605 history + ledger + morning-review endpoints obey scope boundaries
        st_h, raw_h = _get(self.base + "/v1/kittycart/history?scope=project:alpha")
        self.assertEqual(st_h, 200)
        self.assertEqual(json.loads(raw_h.decode())["scope"], "project:alpha")
        st_l, raw_l = _get(self.base + "/v1/kittycart/ledger?scope=project:alpha")
        self.assertEqual(st_l, 200)
        ld = json.loads(raw_l.decode())
        self.assertEqual(ld["scope"], "project:alpha")
        self.assertTrue(len(ld["events"]) >= 1)
        st_mr, raw_mr = _get(self.base + "/v1/kittycart/morning-review?scope=project:alpha")
        self.assertEqual(st_mr, 200)
        mr = json.loads(raw_mr.decode())
        self.assertEqual(mr["scope"], "project:alpha")
        self.assertIs(mr["read_only"], True)
        self.assertIs(mr["zero_promotions_valid"], True)


class _ConcurrentScriptedEngine(MockEngine):
    """Thread-safe parallel MockEngine with prompt-keyed delays and cooperative mid-stream cancel."""

    def __init__(self, tok, *, max_context: int = 8192):
        super().__init__(tok, "ok", max_context=max_context, batch=4)
        self.turn_stats: dict[int, dict] = {}
        self.cancel_token_sent = threading.Event()
        self.allow_cancel_token2 = threading.Event()
        self.alpha_entered = threading.Event()
        self.beta_finished = threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        with self.cv:
            ticket = self.admission.join()
            try:
                while not (self.busy < self.batch and self.admission.may_go(ticket)):
                    self.cv.wait(timeout=0.05)
                    if cancel.is_set():
                        return
                self.busy += 1
                self.peak = max(self.peak, self.busy)
                if stamps is not None:
                    stamps.setdefault("admitted", time.time())
            finally:
                self.admission.leave(ticket)
                self.cv.notify_all()
        try:
            prompt_ids = ids.ids() if hasattr(ids, "ids") else list(ids)
            text = self.tok.decode(prompt_ids)
            if "SLOW_ALPHA" in text:
                self.alpha_entered.set()
                # Wait so beta and cancelled stream finish while alpha is still pre-first-token
                self.beta_finished.wait(timeout=2.0)
                time.sleep(0.18)
                reply = "alpha completed cleanly<|im_end|>"
                toks = self.tok.encode(reply, parse_special=True)[:max_new]
                for t in toks:
                    if cancel.is_set():
                        return
                    yield t
            elif "CANCEL_STREAM" in text:
                toks = self.tok.encode("first chunk ", parse_special=True)
                yield toks[0]
                self.cancel_token_sent.set()
                # Block until client closes socket and cancel/disconnect triggers
                self.allow_cancel_token2.wait(timeout=2.0)
                time.sleep(0.02)
                for t in toks[1:]:
                    if cancel.is_set():
                        return
                    yield t
            else:
                reply = "beta fast<|im_end|>"
                toks = self.tok.encode(reply, parse_special=True)[:max_new]
                for t in toks:
                    if cancel.is_set():
                        return
                    yield t
                self.beta_finished.set()
        finally:
            with self.cv:
                self.busy -= 1
                self.cv.notify_all()


class _TimedPhaseEngine(MockEngine):
    """Emits configurable staged token chunks with explicit inter-stage pauses."""

    def __init__(self, tok, chunks: list[tuple[float, str]], *, max_context: int = 8192):
        super().__init__(tok, "ok", max_context=max_context)
        self._chunks = chunks

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if stamps is not None:
            stamps.setdefault("admitted", time.time())
        sent = 0
        for pause_s, text in self._chunks:
            if pause_s > 0:
                time.sleep(pause_s)
            for t in self.tok.encode(text, parse_special=True):
                if cancel.is_set() or sent >= max_new:
                    return
                yield t
                sent += 1


@unittest.skipUnless(_has_ffi(), "libkittycart_ffi or sibling kittyCart repo not built")
class ReceiptAccountingAndTimingTests(unittest.TestCase):
    """Regression coverage for IP-614 Basalt receipt continuity, concurrency isolation, and ms timing."""

    @classmethod
    def setUpClass(cls):
        for p in (KITTYCART_ROOT / "src", KITTYCART_ROOT / "scripts"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from build_v2_maps_and_facets import write_ekcart02
        from kittycart.container import CartridgeType
        from kittycart.tokenizer import CanonicalLexicalTokenizer

        cls._cls_tmp = tempfile.TemporaryDirectory()
        d = Path(cls._cls_tmp.name)
        cls.pub_dir = d / "pub"
        cls.pub_dir.mkdir()
        tok = CanonicalLexicalTokenizer()

        def make_pack(out_dir: Path, slug: str, rec_id: str, title: str, doc: str, trigger: str, scope: str = "public") -> Path:
            src = {
                "schema": "kittycart-source-v2",
                "cartridge_type": CartridgeType.FACTS_RAG.value,
                "knowledge": {
                    "id": f"ai.abliter8.kittycart.ip614-{slug}",
                    "slug": slug,
                    "name": slug,
                    "revision": "1.0.0",
                    "revision_seq": 1,
                    "valid_from_date": "2026-12-25",
                    "version": "1.0.0",
                    "runtime_hints": [slug],
                },
                "style": {"anti_caricature": [], "exemplars": []},
                "records": [{"id": rec_id, "title": title, "doc": doc, "triggers": [trigger, f"--{trigger}"]}],
                "revocations": [],
            }
            rec_facets = [{
                "record_id": rec_id,
                "title": title,
                "summary": doc[:80],
                "body": doc,
                "triggers": [trigger, f"--{trigger}"],
                "flags": [f"--{trigger}"],
                "entities": [],
                "apis": [],
                "engines": [],
                "cartridge": slug,
                "subsystem": f"{slug}-core",
                "scope": scope,
                "fact_version": f"{slug}-v1",
            }]
            subsystem_maps = [{
                "map_id": f"map-{slug}",
                "cartridge_slug": slug,
                "title": f"{slug} Map",
                "runtime_family": "universal",
                "card_ids": [rec_id],
                "map_text": f"Subsystem summary for {slug}. Check -> {rec_id}.",
                "est_tokens": 18,
                "anti_gist_clean": True,
            }]
            out = out_dir / f"{slug}.ekcart"
            write_ekcart02(src, out, rec_facets, subsystem_maps, tok)
            return out

        make_pack(cls.pub_dir, "engineKitty", "EK-01", "Basalt mmap tuning", "BASALT_PUBLIC_FACT_42 uses --mmap-experts", "basalt-mmap")
        make_pack(cls.pub_dir, "netKitty", "NK-01", "Network health probe", "NET_PUBLIC_FACT_99 checks --net-probe", "net-probe")
        cls.alpha_path = make_pack(d, "alpha", "PA-01", "Alpha deploy key", "ALPHA_BASALT_SECRET_77 lives in alpha", "alpha-deploy", scope="project:alpha")
        cls.beta_path = make_pack(d, "beta", "PB-01", "Beta deploy key", "BETA_BASALT_SECRET_88 lives in beta", "beta-deploy", scope="project:beta")

    @classmethod
    def tearDownClass(cls):
        cls._cls_tmp.cleanup()

    def _start_server(self, engine, *, cvec_enabled: bool = True):
        tmp = tempfile.TemporaryDirectory()
        receipt_path = Path(tmp.name) / "receipts.jsonl"
        tok = engine.tok
        adapter = KittyCartAdapter(
            cartridge_dir=str(self.pub_dir),
            overlays=[f"project:alpha={self.alpha_path}", f"project:beta={self.beta_path}"],
            default_mode="auto",
            receipt_jsonl=str(receipt_path),
            cvec_enabled=cvec_enabled,
        )
        svc = Service(engine, tok, ChatTemplate.from_file(TEMPLATE))
        httpd = serve(svc, port=0)
        httpd.router.shared.kittycart = adapter
        return tmp, receipt_path, svc, adapter, httpd, httpd.server_address[1]

    @staticmethod
    def _stop_server(tmp, adapter, httpd):
        httpd.shutdown()
        httpd.server_close()
        adapter.close()
        tmp.cleanup()

    def test_1001_requests_past_history_wrap_emit_all_receipts(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok</think>\n\nok", max_context=8192)
        tmp, receipt_path, svc, adapter, httpd, port = self._start_server(engine)
        try:
            payload = json.dumps({
                "model": "basalt",
                "max_tokens": 8,
                "temperature": 0,
                "messages": [{"role": "user", "content": "Check --basalt-mmap status"}],
            }).encode("utf-8")
            hdrs = {"Content-Type": "application/json"}
            for idx in range(1001):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                try:
                    conn.request("POST", "/v1/chat/completions", body=payload, headers=hdrs)
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200, f"request {idx} status={resp.status}")
                    resp.read()
                finally:
                    conn.close()

            # Bounded UI history remains capped at 500, while all 1,001 receipts reach JSONL sink
            self.assertEqual(len(svc.history), 500)
            lines = [json.loads(ln) for ln in receipt_path.read_text("utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1001)
            srv_ids = [r.get("server_request_id") for r in lines]
            self.assertEqual(len(set(srv_ids)), 1001)
            self.assertIn("srq_000501", srv_ids)
            self.assertIn("srq_000502", srv_ids)
            self.assertIn("srq_001001", srv_ids)
            self.assertTrue(all(r.get("ttft_ms") is not None for r in lines))
            self.assertTrue(all(r["metric_availability"]["ttft_ms"] for r in lines))
        finally:
            self._stop_server(tmp, adapter, httpd)

    def test_concurrent_interleaved_scopes_out_of_order_and_cancel(self):
        tok = ByteTokenizer()
        engine = _ConcurrentScriptedEngine(tok, max_context=8192)
        tmp, receipt_path, _, adapter, httpd, port = self._start_server(engine)
        results: dict[str, dict] = {}
        try:
            def run_alpha():
                st, hdrs, _ = _post_json(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {"model": "basalt", "max_tokens": 32, "temperature": 0,
                     "messages": [{"role": "user", "content": "SLOW_ALPHA Run --alpha-deploy with --basalt-mmap now"}]},
                    headers={"X-KittyCart-Scope": "project:alpha", "X-KittyCart-Task-Id": "task-a"},
                )
                results["alpha"] = {"status": st, "rid": hdrs.get("x-kittycart-receipt-id")}

            def run_beta():
                st, hdrs, _ = _post_json(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    {"model": "basalt", "max_tokens": 32, "temperature": 0,
                     "messages": [{"role": "user", "content": "FAST_BETA Run --beta-deploy with --net-probe now"}]},
                    headers={"X-KittyCart-Scope": "project:beta", "X-KittyCart-Task-Id": "task-b"},
                )
                results["beta"] = {"status": st, "rid": hdrs.get("x-kittycart-receipt-id")}

            def run_cancel_stream():
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                body = json.dumps({
                    "model": "basalt",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "CANCEL_STREAM Run --beta-deploy with --net-probe now"}],
                }).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=body, headers={
                    "Content-Type": "application/json",
                    "X-KittyCart-Scope": "project:beta",
                    "X-KittyCart-Task-Id": "task-cancel",
                })
                resp = conn.getresponse()
                results["cancel_status"] = resp.status
                results["cancel_rid"] = resp.getheader("X-KittyCart-Receipt-Id")
                engine.cancel_token_sent.wait(timeout=2.0)
                conn.close()
                engine.allow_cancel_token2.set()

            t_alpha = threading.Thread(target=run_alpha)
            t_alpha.start()
            self.assertTrue(engine.alpha_entered.wait(timeout=2.0))

            t_beta = threading.Thread(target=run_beta)
            t_cancel = threading.Thread(target=run_cancel_stream)
            t_beta.start()
            t_cancel.start()
            t_beta.join(timeout=10.0)
            t_cancel.join(timeout=10.0)
            t_alpha.join(timeout=10.0)

            self.assertEqual(results["alpha"]["status"], 200)
            self.assertEqual(results["beta"]["status"], 200)
            self.assertEqual(results["cancel_status"], 200)

            # Give handler finally: a brief moment after socket close on the cancel worker thread
            for _ in range(40):
                rows = [json.loads(ln) for ln in receipt_path.read_text("utf-8").splitlines() if ln.strip()]
                if len(rows) >= 3:
                    break
                time.sleep(0.025)
            self.assertEqual(len(rows), 3, rows)
            by_task = {r.get("task_id"): r for r in rows}
            self.assertEqual(set(by_task.keys()), {"task-a", "task-b", "task-cancel"})
            self.assertEqual(len({r.get("server_request_id") for r in rows}), 3)

            ra, rb, rc = by_task["task-a"], by_task["task-b"], by_task["task-cancel"]
            # Beta finished before alpha (out of arrival order) without borrowing alpha's slow TTFT
            self.assertLess(rows.index(rb), rows.index(ra))
            self.assertEqual(rb["scope"], "project:beta")
            self.assertEqual(rb["map_id"], "map-netKitty")
            self.assertEqual(rb["card_versions"], {"NK-01": "netKitty-v1", "PB-01": "beta-v1"})
            self.assertNotIn("PA-01", rb["delivered_cards"])
            self.assertLess(rb["ttft_ms"], 100.0)

            self.assertEqual(ra["scope"], "project:alpha")
            self.assertEqual(ra["map_id"], "map-engineKitty")
            self.assertEqual(ra["card_versions"], {"EK-01": "engineKitty-v1", "PA-01": "alpha-v1"})
            self.assertNotIn("PB-01", ra["delivered_cards"])
            self.assertGreaterEqual(ra["ttft_ms"], 140.0)

            self.assertEqual(rc["scope"], "project:beta")
            self.assertEqual(rc["map_id"], "map-netKitty")
            self.assertIn(rc["finish"], ("cancel", "disconnect"))
            self.assertEqual(rc["card_versions"], {"NK-01": "netKitty-v1", "PB-01": "beta-v1"})
        finally:
            self._stop_server(tmp, adapter, httpd)

    def test_ttft_unit_conversions_and_cvec_off(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "</think>\n\nok", max_context=8192)
        engine.spawn = ("basalt", ["--ablate", "/tmp/edit.safetensors", "--ablate-mode", "request"], None, None, None)
        tmp, receipt_path, _, adapter, httpd, port = self._start_server(engine, cvec_enabled=False)
        try:
            # Direct unit tests for ttft_s -> ttft_ms, 0.0, None, and both-present
            cases = [
                ("case-sec", {"ttft_s": 0.25, "prompt_tokens": 10, "output_tokens": 2}),
                ("case-zero", {"ttft_ms": 0.0, "prompt_tokens": 10, "output_tokens": 2}),
                ("case-null", {"ttft_ms": None, "ttft_s": None, "prompt_tokens": 10, "output_tokens": 0}),
                ("case-both", {"ttft_ms": 123.4, "ttft_s": 0.25, "prompt_tokens": 10, "output_tokens": 2}),
            ]
            for tid, hist_row in cases:
                dec = adapter.route_prompt("Check --basalt-mmap", scope="public")
                adapter.record_completion(dec, hist_row, time.perf_counter(), task_id=tid)

            # Live HTTP request with cvec_enabled=False must leave experimental_speed_projection untouched
            st, hdrs, _ = _post_json(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                {"model": "basalt", "max_tokens": 8, "temperature": 0,
                 "messages": [{"role": "user", "content": "Check --basalt-mmap status"}]},
                headers={"X-KittyCart-Task-Id": "case-cvec-off"},
            )
            self.assertEqual(st, 200)
            self.assertIs(engine.requests[0][1].get("experimental_speed_projection"), False)
            st_exp, _, fx = _post_json(f"http://127.0.0.1:{port}/v1/kittycart/export-regression/{hdrs['x-kittycart-receipt-id']}", {})
            self.assertEqual(st_exp, 200)
            self.assertEqual(fx["origin"], "delivery_receipt_unverified")
            self.assertIs(fx["verified_for_learning"], False)

            by_task = {
                r["task_id"]: r
                for r in (json.loads(ln) for ln in receipt_path.read_text("utf-8").splitlines() if ln.strip())
            }
            self.assertEqual(by_task["case-sec"]["ttft_ms"], 250.0)
            self.assertTrue(by_task["case-sec"]["metric_availability"]["ttft_ms"])
            self.assertEqual(by_task["case-zero"]["ttft_ms"], 0.0)
            self.assertTrue(by_task["case-zero"]["metric_availability"]["ttft_ms"])
            self.assertIsNone(by_task["case-null"].get("ttft_ms"))
            self.assertFalse(by_task["case-null"]["metric_availability"]["ttft_ms"])
            self.assertEqual(by_task["case-both"]["ttft_ms"], 123.4)

            cvec_row = by_task["case-cvec-off"]
            self.assertIs(cvec_row["projection_applied"], False)
            self.assertEqual(cvec_row["projection_source"], "cvec_disabled")
        finally:
            self._stop_server(tmp, adapter, httpd)

    def test_reasoning_then_visible_and_tool_only_phase_timings(self):
        tok = ByteTokenizer()
        # Case 1: reasoning first, then visible prose after 60 ms
        eng_reason = _TimedPhaseEngine(tok, [
            (0.0, "thinking step one "),
            (0.06, "</think>\n\nVisible final answer.<|im_end|>"),
        ])
        tmp1, rp1, _, ad1, hd1, p1 = self._start_server(eng_reason)
        try:
            st, _, _ = _post_json(
                f"http://127.0.0.1:{p1}/v1/chat/completions",
                {"model": "basalt", "max_tokens": 64, "temperature": 0,
                 "messages": [{"role": "user", "content": "Check --basalt-mmap"}]},
                headers={"X-KittyCart-Task-Id": "phase-reason-visible"},
            )
            self.assertEqual(st, 200)
            row = json.loads(rp1.read_text("utf-8").splitlines()[0])
            self.assertIsNotNone(row.get("ttft_ms"))
            self.assertIsNotNone(row.get("first_visible_ms"))
            self.assertGreaterEqual(row["first_visible_ms"], row["ttft_ms"] + 45.0)
            self.assertIsNone(row.get("first_tool_ms"))
            self.assertTrue(row["metric_availability"]["first_visible_ms"])
            self.assertFalse(row["metric_availability"]["first_tool_ms"])
        finally:
            self._stop_server(tmp1, ad1, hd1)

        # Case 2: tool-only response after thinking — first_tool_ms set, first_visible_ms remains None
        eng_tool = _TimedPhaseEngine(tok, [
            (0.0, "deciding tool call "),
            (0.05, "</think>\n\n<tool_call>\n<function=check_health>\n<parameter=port>\n8741\n</parameter>\n</function>\n</tool_call><|im_end|>"),
        ])
        tmp2, rp2, _, ad2, hd2, p2 = self._start_server(eng_tool)
        try:
            st, _, body = _post_json(
                f"http://127.0.0.1:{p2}/v1/chat/completions",
                {
                    "model": "basalt",
                    "max_tokens": 512,
                    "temperature": 0,
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "check_health",
                            "parameters": {
                                "type": "object",
                                "properties": {"port": {"type": "integer"}},
                                "required": ["port"],
                            },
                        },
                    }],
                    "messages": [{"role": "user", "content": "Check --basalt-mmap"}],
                },
                headers={"X-KittyCart-Task-Id": "phase-tool-only"},
            )
            self.assertEqual(st, 200)
            msg = body["choices"][0]["message"]
            self.assertTrue(msg.get("tool_calls"), msg)
            row = json.loads(rp2.read_text("utf-8").splitlines()[0])
            self.assertIsNotNone(row.get("ttft_ms"))
            self.assertIsNotNone(row.get("first_tool_ms"))
            self.assertGreaterEqual(row["first_tool_ms"], row["ttft_ms"] + 40.0)
            self.assertIsNone(row.get("first_visible_ms"))
            self.assertTrue(row["metric_availability"]["first_tool_ms"])
            self.assertFalse(row["metric_availability"]["first_visible_ms"])
        finally:
            self._stop_server(tmp2, ad2, hd2)

    def test_split_turn_prefix_invariance_and_model_id(self):
        """IP-617: Basalt keeps caller system + immutable map in messages[0] and volatile cards on user turn."""
        from serve.kittycart_adapter import inject_split_context_into_messages

        caller_sys = "You are a concise systems assistant."
        map_blk = '<kittycart_subsystem_map id="map-eng">\n- Basalt -> EK-09\n</kittycart_subsystem_map>'
        turn_a = "<kittycart_verified_reference>\n[EK-09] --checkpoint-pool-mib\n</kittycart_verified_reference>"
        turn_b = "<kittycart_verified_reference>\n[EK-12] --ram-reserve-mib\n</kittycart_verified_reference>"

        ma = [{"role": "system", "content": caller_sys}, {"role": "user", "content": "Question A?"}]
        inject_split_context_into_messages(ma, map_blk, turn_a)
        mb = [{"role": "system", "content": caller_sys}, {"role": "user", "content": "Question B?"}]
        inject_split_context_into_messages(mb, map_blk, turn_b)
        self.assertEqual(ma[0]["content"], mb[0]["content"])
        self.assertTrue(ma[0]["content"].startswith(caller_sys))
        self.assertIn(map_blk, ma[0]["content"])
        self.assertNotIn("<kittycart_verified_reference>", ma[0]["content"])
        self.assertIn(turn_a, ma[1]["content"])
        self.assertIn(turn_b, mb[1]["content"])

        # Prior-turn echoed tags are stripped cleanly on multi-turn follow-up
        m2 = [
            {"role": "system", "content": ma[0]["content"]},
            {"role": "user", "content": ma[1]["content"]},
            {"role": "assistant", "content": "Answer A."},
            {"role": "user", "content": "Question B?"},
        ]
        inject_split_context_into_messages(m2, map_blk, turn_b)
        self.assertEqual(m2[0]["content"], ma[0]["content"])
        self.assertNotIn("<kittycart_verified_reference>", m2[1]["content"])
        self.assertIn("Question A?", m2[1]["content"])
        self.assertIn(turn_b, m2[3]["content"])


if __name__ == "__main__":
    unittest.main()
