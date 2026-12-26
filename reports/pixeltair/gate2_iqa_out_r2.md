<!-- Public copy: the reviewer's final answer. The raw transcript before it (commands and file
     contents) is kept in the private records and left out here. -->

## A. Round-1 dispositions

| Finding | Disposition | Verification |
|---|---|---|
| G2-IQA-01 | **RESOLVED** | `compare_with_unit_records.py:46–55,66–92` reproduces UniT’s summation order, compares six-decimal strings and applies the exact decimal threshold. |
| G2-IQA-02 | **RESOLVED** | `compare_with_unit_records.py:31–43` rejects duplicate IDs, missing means and incorrect full-precision means. |
| G2-IQA-03 | **RESOLVED** | `unit_iqa.py:39–40,61–76` detects case-insensitive PNG extensions and rejects unexpected image formats and bit depths. |
| G2-IQA-04 | **RESOLVED** | `test_unit_iqa.py:38–44,73–76` uses four distinct intensities and asymmetric metrics with correct expected scores. |

I independently repeated all three SA-Text probes.

| Probe | New checker result |
|---|---|
| LPIPS `0.29280000925064087` | `0.249241` versus `0.249242`, DIFFER, exit 1 |
| Twelve alternating SSIM differences of `0.0010000005` | 98.80%, FAILED, exit 1 |
| CLIPIQA mean truncated to `0.6` | Incorrect mean rejected, exit 1 |

Exactly `0.001` differences and exactly 99% qualifying images both correctly pass.

## B. New defects

**G2-IQA-R2-01 — MINOR — `scripts/iqa/unit_iqa.py:70–75,82–83`.** The header check assumes a well-formed PNG chunk sequence. I constructed a malformed PNG containing an RGB8 IHDR followed by an RGB16 IHDR. The check accepted it, Pillow decoded the second header and the scorer silently discarded the low bytes. An RGBA second header likewise passed.

Smallest fix: require the first chunk to be the 13-byte IHDR and reject duplicate IHDR chunks before IDAT.

This affects malformed inputs outside the intended workload. All 11,082 restored files inspected have exactly one IHDR immediately followed by IDAT.

Valid RGB8 PNGs with ancillary chunks and Adam7 interlacing passed with exact tensor values. Genuine RGB16 and RGBA PNGs were refused. All ten intended folders passed `read_pairs`, covering 9,235 correctly paired images in manifest order.

## C. Notes

All **27 CPU tests passed**. Both genuine CSVs passed, all 14,776 values independently matched the four-decimal records, and all 16 aggregate means matched exactly. The acceptance provenance hashes match `frozen_r21`. Its scoring computation is unchanged in `frozen_r21c` (`unit_iqa.py:26–36,80–113,154–162`).

No GPU scoring was repeated. No repository files were modified. No BLOCKER or MAJOR remains.

GATE2_IQA_R2_VERDICT: PASS
