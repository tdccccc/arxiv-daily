from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server import (  # noqa: E402
    MAX_TABLE_COLUMNS,
    PROTOCOL_VERSION,
    SidecarHTTPServer,
    document_to_protocol,
    is_loopback_host_header,
)


class FakeParser:
    provenance = {"id": "docling", "version": "fixture"}
    capabilities = ["page-text", "document-structure", "document-metadata"]
    max_request_bytes = 32
    max_response_bytes = 4_096

    def __init__(self) -> None:
        self.payloads: list[bytes] = []
        self.max_pages_calls: list[int | None] = []

    def parse_pdf_bytes(self, payload: bytes, *, max_pages: int | None = None) -> dict[str, object]:
        self.payloads.append(payload)
        self.max_pages_calls.append(max_pages)
        return {
            "mediaType": "application/pdf",
            "metadata": {"title": "Structured fixture"},
            "blocks": [{
                "kind": "heading",
                "text": "Methods",
                "headingLevel": 1,
                "locator": {"page": 2, "block": 0, "charStart": 0, "charEnd": 7},
            }],
        }


class SidecarServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = FakeParser()
        self.server = SidecarHTTPServer(("127.0.0.1", 0), self.parser)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=2)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response.status, payload

    def test_capabilities_are_loopback_protocol_metadata_without_a_request_body(self) -> None:
        status, payload = self.request("GET", "/v1/capabilities")

        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), {
            "protocolVersion": PROTOCOL_VERSION,
            "parser": self.parser.provenance,
            "capabilities": self.parser.capabilities,
            "maxRequestBytes": self.parser.max_request_bytes,
            "maxResponseBytes": self.parser.max_response_bytes,
        })
        self.assertEqual(self.parser.payloads, [])

    def test_docling_body_items_keep_reading_order_and_page_locators(self) -> None:
        provenance = [SimpleNamespace(page_no=3)]
        document = SimpleNamespace(iterate_items=lambda: iter([
            (SimpleNamespace(
                label="section_header",
                text="3 Methods",
                level=2,
                prov=provenance,
            ), 1),
            (SimpleNamespace(
                label="table",
                data=SimpleNamespace(table_cells=[
                    SimpleNamespace(start_row_offset_idx=0, start_col_offset_idx=0, text="Method"),
                    SimpleNamespace(start_row_offset_idx=0, start_col_offset_idx=1, text="Score"),
                    SimpleNamespace(start_row_offset_idx=1, start_col_offset_idx=0, text="Docling"),
                    SimpleNamespace(start_row_offset_idx=1, start_col_offset_idx=1, text="1.0"),
                ]),
                prov=provenance,
            ), 1),
            (SimpleNamespace(
                label="caption",
                text="Table 1: Fixture results",
                prov=provenance,
            ), 1),
        ]))

        parsed = document_to_protocol(document)

        self.assertEqual(parsed, {
            "mediaType": "application/pdf",
            "blocks": [
                {
                    "kind": "heading",
                    "text": "3 Methods",
                    "headingLevel": 2,
                    "locator": {"page": 3, "block": 0, "charStart": 0, "charEnd": 9},
                },
                {
                    "kind": "table",
                    "text": "Method | Score\nDocling | 1.0",
                    "locator": {"page": 3, "block": 1, "charStart": 0, "charEnd": 28},
                },
                {
                    "kind": "caption",
                    "text": "Table 1: Fixture results",
                    "locator": {"page": 3, "block": 2, "charStart": 0, "charEnd": 24},
                },
            ],
        })

    def test_maps_docling_title_label_to_heading_and_metadata_instead_of_section_headers(self) -> None:
        page1 = [SimpleNamespace(page_no=1)]
        document = SimpleNamespace(iterate_items=lambda: iter([
            (SimpleNamespace(label="section_header", text="1 Introduction", level=1, prov=page1), 1),
            (SimpleNamespace(label="title", text="Attention Is All You Need", prov=page1), 0),
            (SimpleNamespace(label="section_header", text="3 Methods", level=1, prov=page1), 1),
        ]))

        parsed = document_to_protocol(document)

        self.assertEqual(parsed["metadata"], {"title": "Attention Is All You Need"})
        self.assertEqual(parsed["blocks"][1], {
            "kind": "heading",
            "text": "Attention Is All You Need",
            "headingLevel": 1,
            "locator": {"page": 1, "block": 1, "charStart": 0, "charEnd": 25},
        })

    def test_skips_whitespace_headings_and_none_provenance_without_crashing(self) -> None:
        document = SimpleNamespace(iterate_items=lambda: iter([
            (SimpleNamespace(label="section_header", text="   \t\n  ", prov=[SimpleNamespace(page_no=1)]), 1),
            (SimpleNamespace(label="text", text="Missing prov", prov=None), 1),
            (SimpleNamespace(label="title", text="Robust Title", prov=[SimpleNamespace(page_no=1)]), 0),
        ]))

        parsed = document_to_protocol(document)

        self.assertEqual(parsed["metadata"], {"title": "Robust Title"})
        self.assertEqual(len(parsed["blocks"]), 1)
        self.assertEqual(parsed["blocks"][0]["text"], "Robust Title")

    def test_rejects_oversized_table_column_offsets(self) -> None:
        document = SimpleNamespace(iterate_items=lambda: iter([
            (SimpleNamespace(
                label="table",
                data=SimpleNamespace(table_cells=[
                    SimpleNamespace(
                        start_row_offset_idx=0,
                        start_col_offset_idx=MAX_TABLE_COLUMNS,
                        text="Overflow",
                    ),
                ]),
                prov=[SimpleNamespace(page_no=1)],
            ), 1),
        ]))

        with self.assertRaises(ValueError):
            document_to_protocol(document)

    def test_document_to_protocol_respects_max_pages(self) -> None:
        document = SimpleNamespace(iterate_items=lambda: iter([
            (SimpleNamespace(label="title", text="Short Title", prov=[SimpleNamespace(page_no=1)]), 0),
            (SimpleNamespace(label="text", text="Page 2 body", prov=[SimpleNamespace(page_no=2)]), 1),
            (SimpleNamespace(label="text", text="Page 3 body", prov=[SimpleNamespace(page_no=3)]), 1),
        ]))

        parsed = document_to_protocol(document, max_pages=2)

        self.assertEqual([b["locator"]["page"] for b in parsed["blocks"]], [1, 2])

    def test_docling_locator_offsets_use_utf16_code_units(self) -> None:
        document = SimpleNamespace(iterate_items=lambda: iter([(
            SimpleNamespace(
                label="caption",
                text="Note 😀",
                prov=[SimpleNamespace(page_no=1)],
            ),
            1,
        )]))

        parsed = document_to_protocol(document)

        self.assertEqual(parsed["blocks"][0]["locator"]["charEnd"], 7)

    def test_parse_accepts_one_pdf_byte_body_and_never_receives_a_path(self) -> None:
        status, payload = self.request(
            "POST",
            "/v1/parse",
            body=b"%PDF-fixture",
            headers={"Content-Type": "application/pdf"},
        )

        self.assertEqual(status, 200)
        self.assertEqual(self.parser.payloads, [b"%PDF-fixture"])
        self.assertEqual(json.loads(payload), {
            "protocolVersion": PROTOCOL_VERSION,
            "parser": self.parser.provenance,
            "document": {
                "mediaType": "application/pdf",
                "metadata": {"title": "Structured fixture"},
                "blocks": [{
                    "kind": "heading",
                    "text": "Methods",
                    "headingLevel": 1,
                    "locator": {"page": 2, "block": 0, "charStart": 0, "charEnd": 7},
                }],
            },
        })

    def test_rejects_non_protocol_routes_queries_content_types_and_oversized_bodies(self) -> None:
        for method, path, body, headers in [
            ("GET", "/v1/capabilities?path=/private/library", None, {}),
            ("POST", "/v1/parse", b"not-pdf", {"Content-Type": "text/plain"}),
            ("POST", "/v1/parse", b"x" * 33, {"Content-Type": "application/pdf"}),
        ]:
            with self.subTest(path=path, headers=headers):
                status, _ = self.request(method, path, body=body, headers=headers)
                self.assertIn(status, {400, 404, 413, 415})
        self.assertEqual(self.parser.payloads, [])

    def test_validates_loopback_host_header_against_dns_rebinding(self) -> None:
        self.assertTrue(is_loopback_host_header("127.0.0.1"))
        self.assertTrue(is_loopback_host_header("127.0.0.1:5001"))
        self.assertTrue(is_loopback_host_header("[::1]:5001"))
        self.assertTrue(is_loopback_host_header("localhost:5001"))
        for bad in [None, "", "evil.com:5001", "127.0.0.1.evil.com:5001", "localhost.evil.com", "127.0.0.1:0"]:
            self.assertFalse(is_loopback_host_header(bad), msg=f"expected invalid host: {bad!r}")

        status, payload = self.request("GET", "/v1/capabilities", headers={"Host": "evil.com:5001"})
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(payload), {"error": "forbidden-host"})

        status, payload = self.request(
            "POST",
            "/v1/parse",
            body=b"%PDF-fixture",
            headers={"Content-Type": "application/pdf", "Host": "127.0.0.1.evil.com:5001"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(json.loads(payload), {"error": "forbidden-host"})
        self.assertEqual(self.parser.payloads, [])

    def test_passes_x_max_pages_header_and_rejects_invalid_values(self) -> None:
        status, _ = self.request(
            "POST",
            "/v1/parse",
            body=b"%PDF-fixture",
            headers={"Content-Type": "application/pdf", "X-Max-Pages": "2"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.parser.max_pages_calls, [2])

        for bad in ["0", "-1", "abc", "100001"]:
            status, payload = self.request(
                "POST",
                "/v1/parse",
                body=b"%PDF-fixture",
                headers={"Content-Type": "application/pdf", "X-Max-Pages": bad},
            )
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(payload), {"error": "invalid-max-pages"})
