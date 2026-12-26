"""Tests for Basalt's optional `kittyCart` v2 adapter (`serve/kittycart_adapter.py`)."""
from __future__ import annotations

import json
import sys
import tempfile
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


if __name__ == "__main__":
    unittest.main()
