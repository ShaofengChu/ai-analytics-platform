"""Deterministic generator for 12 realistic JA/EN multi-format business documents (M3).

Generates:
- 5 PDFs (with complex multi-column tables) using ReportLab + Windows YuMincho TTF
- 3 DOCX files (structured headings + tables) using python-docx
- 2 PPTX files (slides + tables) using python-pptx
- 2 Markdown files
- docs/raw_assets/assets_metadata.yaml (lang, doc_type, acl_roles, effective_date, title)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from docx import Document as DocxDocument
from pptx import Presentation
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "docs" / "raw_assets"
JA_DIR = ASSETS_DIR / "ja"
EN_DIR = ASSETS_DIR / "en"
METADATA_PATH = ASSETS_DIR / "assets_metadata.yaml"

JA_FONT_CANDIDATES = [
    (Path(r"C:\Windows\Fonts\yumin.ttf"), None),
    (Path(r"C:\Windows\Fonts\msgothic.ttc"), 0),
    (Path(r"C:\Windows\Fonts\meiryo.ttc"), 0),
]
JA_FONT_NAME = "JaBodyFont"


def _register_ja_font() -> str:
    if JA_FONT_NAME in pdfmetrics.getRegisteredFontNames():
        return JA_FONT_NAME
    for path, subfont in JA_FONT_CANDIDATES:
        if path.exists():
            kwargs: dict[str, Any] = {}
            if subfont is not None:
                kwargs["subfontIndex"] = subfont
            pdfmetrics.registerFont(TTFont(JA_FONT_NAME, str(path), **kwargs))
            return JA_FONT_NAME
    raise FileNotFoundError("No Japanese TrueType font found under C:\\Windows\\Fonts.")


def _build_pdf(
    output_path: Path,
    title: str,
    sections: list[dict[str, Any]],
    use_ja_font: bool = False,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    font_name = _register_ja_font() if use_ja_font else "Helvetica"
    bold_font = font_name if use_ja_font else "Helvetica-Bold"

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=base_styles["Title"],
        fontName=bold_font,
        fontSize=16,
        leading=21,
        spaceAfter=10,
        textColor=colors.HexColor("#1a365d"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=base_styles["Heading2"],
        fontName=bold_font,
        fontSize=12,
        leading=16,
        spaceBefore=10,
        spaceAfter=5,
        textColor=colors.HexColor("#2c5282"),
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=base_styles["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=14,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "CellText",
        parent=base_styles["Normal"],
        fontName=font_name,
        fontSize=8.5,
        leading=11.5,
    )
    header_cell_style = ParagraphStyle(
        "HeaderCellText",
        parent=base_styles["Normal"],
        fontName=bold_font,
        fontSize=8.5,
        leading=11.5,
        textColor=colors.white,
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title,
    )
    story: list[Any] = [Paragraph(title, title_style), Spacer(1, 4 * mm)]

    usable_width = A4[0] - 32 * mm
    for sec in sections:
        story.append(Paragraph(sec["heading"], h2_style))
        for para in sec.get("paragraphs", []):
            story.append(Paragraph(para, body_style))
        if sec.get("table"):
            rows = sec["table"]
            num_cols = len(rows[0])
            col_widths = sec.get("col_widths") or [usable_width / num_cols] * num_cols
            table_data: list[list[Any]] = []
            for r_idx, row in enumerate(rows):
                style = header_cell_style if r_idx == 0 else cell_style
                table_data.append([Paragraph(str(cell), style) for cell in row])
            tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#ebf4ff")]),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#a0aec0")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(Spacer(1, 2 * mm))
            story.append(tbl)
            story.append(Spacer(1, 4 * mm))

    doc.build(story)


def _build_docx(output_path: Path, title: str, sections: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = DocxDocument()
    doc.add_heading(title, level=0)
    for sec in sections:
        doc.add_heading(sec["heading"], level=1)
        for para in sec.get("paragraphs", []):
            doc.add_paragraph(para)
        if sec.get("table"):
            rows = sec["table"]
            tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
            tbl.style = "Table Grid"
            for r_idx, row in enumerate(rows):
                for c_idx, cell in enumerate(row):
                    tbl.cell(r_idx, c_idx).text = str(cell)
    doc.save(str(output_path))


def _build_pptx(output_path: Path, title: str, slides_spec: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Title slide
    slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title
    slide.placeholders[1].text = "AI-Ready Data Platform — Enterprise Knowledge Asset"

    blank_layout = prs.slide_layouts[5]
    for spec in slides_spec:
        s = prs.slides.add_slide(blank_layout)
        s.shapes.title.text = spec["title"]
        top_in = 1.4
        if spec.get("bullets"):
            tx_box = s.shapes.add_textbox(Inches(0.7), Inches(top_in), Inches(11.8), Inches(2.0))
            tf = tx_box.text_frame
            tf.word_wrap = True
            for idx, b in enumerate(spec["bullets"]):
                p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                p.text = f"• {b}"
                p.font.size = Pt(16)
            top_in += 2.2
        if spec.get("table"):
            rows = spec["table"]
            tbl_shape = s.shapes.add_table(
                len(rows), len(rows[0]), Inches(0.7), Inches(top_in), Inches(11.8), Inches(2.6)
            )
            tbl = tbl_shape.table
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    cell = tbl.cell(r_idx, c_idx)
                    cell.text = str(val)
                    for p in cell.text_frame.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(13)
                            run.font.bold = r_idx == 0

    prs.save(str(output_path))


def generate_all_assets(base_dir: Path = ASSETS_DIR) -> dict[str, dict[str, Any]]:
    ja_dir = base_dir / "ja"
    en_dir = base_dir / "en"
    ja_dir.mkdir(parents=True, exist_ok=True)
    en_dir.mkdir(parents=True, exist_ok=True)

    # 1. EN PDF: Logistics SLA 2025
    _build_pdf(
        en_dir / "logistics_sla_2025.pdf",
        title="Global Fulfillment & Logistics SLA Manual (2025)",
        sections=[
            {
                "heading": "1. Fulfillment Center SLA & Delay Penalty Table",
                "paragraphs": [
                    "Effective 2025-01-01, all regional fulfillment centers must meet the dispatch SLA and weekly late-rate targets defined below. Penalties apply automatically when a distribution center exceeds either the delay hours threshold or the weekly late-rate threshold."
                ],
                "table": [
                    ["Distribution Center", "Standard Dispatch SLA", "Delay Penalty Threshold", "Weekly Late Rate Limit", "Penalty per Delayed Parcel", "Monthly Rebate"],
                    ["Tokyo-East", "24 hours", "> 48 hours delay", "> 3.5%", "$18.50", "5%"],
                    ["Osaka-West", "24 hours", "> 48 hours delay", "> 4.0%", "$17.00", "4%"],
                    ["Memphis TN", "36 hours", "> 60 hours delay", "> 4.5%", "$14.00", "3%"],
                    ["Chicago IL", "36 hours", "> 60 hours delay", "> 4.5%", "$15.00", "3%"],
                    ["Houston TX", "48 hours", "> 72 hours delay", "> 5.0%", "$12.50", "2%"],
                ],
            },
            {
                "heading": "2. Escalation & Exception Reporting",
                "paragraphs": [
                    "If Tokyo-East breaches the 48-hour delay penalty threshold or exceeds a 3.5% weekly late rate, Logistics Ops must issue a corrective action notice within 24 hours and reroute overflow orders to Osaka-West.",
                    "Force majeure exclusions require written VP Operations sign-off within 5 business days of the incident.",
                ],
            },
        ],
        use_ja_font=False,
    )

    # 2. JA PDF: Women's Sizing Change 2026
    _build_pdf(
        ja_dir / "womens_sizing_change_2026.pdf",
        title="レディース商品サイズ表改定通知（2026年秋冬EUスリムフィット）",
        sections=[
            {
                "heading": "1. 改定概要および対象SKU",
                "paragraphs": [
                    "2026年10月1日より、レディース（Women）カテゴリの一部定番商品（対象SKUシリーズ：WM-JP-2048）について、欧州共通基準（EU Slim Fit）に合わせた寸法改定を実施しました。",
                    "改定直後に「size_too_small（サイズが小さい）」を理由とする返品率上昇が懸念されるため、直近15分窓口で返品率が25%を超過した場合は速やかにアラートを発報し、EC商品ページのサイズガイド更新と在庫バッチ確認を行います。",
                ],
            },
            {
                "heading": "2. 旧寸法・新寸法比較表（WM-JP-2048シリーズ）",
                "paragraphs": [
                    "改定前（旧日本基準）と改定後（EUスリムフィット）の主要寸法差は以下の通りです。特にMサイズおよびLサイズのウエスト・胸囲が縮小されています。"
                ],
                "table": [
                    ["サイズ", "部位", "旧寸法 (cm)", "新寸法 (cm)", "差分 (cm)", "備考"],
                    ["S", "胸囲 / ウエスト", "84.0 / 64.0", "82.0 / 62.0", "-2.0 cm", "軽微なフィット調整"],
                    ["M", "胸囲 / ウエスト", "89.0 / 69.0", "86.0 / 66.0", "-3.0 cm", "サイズ交換急増リスク高"],
                    ["L", "胸囲 / ウエスト", "95.0 / 75.0", "91.5 / 71.5", "-3.5 cm", "旧M顧客はXL検討推奨"],
                ],
            },
            {
                "heading": "3. 顧客サポート・返品対応方針",
                "paragraphs": [
                    "WM-JP-2048シリーズのサイズ不一致返品については、商品到着後30日以内であれば初回サイズ交換送料を無料とします。Tokyo-East物流拠点では旧タグ混入防止の抜取検品率を20%へ引き上げています。"
                ],
            },
        ],
        use_ja_font=True,
    )

    # 3. JA PDF: Return Policy 2025
    _build_pdf(
        ja_dir / "return_policy_2025.pdf",
        title="返品・返金ポリシー規程（2025年版）",
        sections=[
            {
                "heading": "1. カテゴリ別返品受付期限と手数料一覧",
                "paragraphs": [
                    "お客様都合による返品の受付期限、返送料負担、および再入庫手数料は商品カテゴリごとに下記の通り定めます。不良品・誤配送の場合は全カテゴリで当社負担とします。"
                ],
                "table": [
                    ["商品カテゴリ", "返品受付期限", "未開封条件", "お客様都合手数料 / 返送料", "交換対応"],
                    ["Outerwear & Coats", "30日以内", "タグ付き未使用", "¥0（無料）", "在庫ありなら可"],
                    ["Swim（水着）", "14日以内", "未開封・衛生シール必須", "¥550", "衛生上不可（返品のみ）"],
                    ["Jeans（ジーンズ）", "30日以内", "未洗濯・裾上げ前", "初回サイズ交換無料", "1回まで無料交換"],
                    ["Accessories（小物）", "21日以内", "タグ取り外し不可", "タグ欠損時10%手数料", "原則返品後再注文"],
                ],
            },
            {
                "heading": "2. 返金処理リードタイム",
                "paragraphs": [
                    "物流拠点での受領検品完了後、クレジットカード決済への返金処理は原則3〜5営業日以内に完了します。システム上の純売上（net_revenue）は返品確定時点で除外されます。"
                ],
            },
        ],
        use_ja_font=True,
    )

    # 4. EN PDF: Global Pricing Handbook 2025 (analyst + exec ONLY)
    _build_pdf(
        en_dir / "global_pricing_handbook_2025.pdf",
        title="Global Pricing & Gross Margin Handbook (2025)",
        sections=[
            {
                "heading": "1. Regional Tax, FX Buffer & Target Gross Margin Floors",
                "paragraphs": [
                    "All catalog retail prices must preserve the target gross margin floor after regional consumption taxes and foreign exchange hedging buffers. Access to this handbook is restricted to analyst and exec roles."
                ],
                "table": [
                    ["Region / Country", "Tax Rate", "FX Hedging Buffer", "Target Gross Margin Floor", "Currency"],
                    ["Japan", "10% JCT", "4.5%", "42.0%", "JPY"],
                    ["United States", "State avg 7.5%", "0.0%", "45.0%", "USD"],
                    ["Germany", "19% VAT", "3.0%", "40.5%", "EUR"],
                    ["United Kingdom", "20% VAT", "3.5%", "41.0%", "GBP"],
                ],
            },
            {
                "heading": "2. Clearance Markdown Approval Limits",
                "paragraphs": [
                    "Standard seasonal markdowns may not exceed 35% off retail price without written VP Commercial approval. Any clearance event pushing regional gross margin below floor requires an exception ticket."
                ],
            },
        ],
        use_ja_font=False,
    )

    # 5. EN PDF: Exec Confidential Brief (exec ONLY)
    _build_pdf(
        en_dir / "exec_board_compensation_and_ma_2026.pdf",
        title="CONFIDENTIAL: Board M&A Briefing & Executive Incentives (2026)",
        sections=[
            {
                "heading": "1. Project Kestrel Acquisition Parameters",
                "paragraphs": [
                    "STRICTLY CONFIDENTIAL — EXEC ROLE ONLY. The board has authorized preliminary due diligence for Project Kestrel, a regional outerwear fulfillment specialist.",
                ],
                "table": [
                    ["Parameter", "Approved Value", "Governance Condition"],
                    ["M&A Codename", "Project Kestrel", "Board NDA Tier-0"],
                    ["Proposed Valuation", "$48.5M", "Subject to Q2 EBITDA audit"],
                    ["Executive Bonus Multiplier", "1.45x", "Triggered above $12.0M net revenue"],
                    ["Minimum Margin Covenant", "38.5%", "Consolidated gross margin"],
                ],
            },
        ],
        use_ja_font=False,
    )

    # 6. JA DOCX: Exec Confidential Strategy (exec ONLY)
    _build_docx(
        ja_dir / "exec_fy2026_margin_strategy_confidential.docx",
        title="【極秘・役員限定】FY2026 粗利改善・リベート戦略メモ",
        sections=[
            {
                "heading": "1. 極秘プロジェクト概要（プロジェクト隼（ハヤブサ））",
                "paragraphs": [
                    "本資料はexecロール専用です。FY2026に向けて、Outerwear & Coats カテゴリの主要サプライヤーと年間リベート率 7.8% の特別契約を交渉中です。",
                    "財務健全性のため、連結最低現預金残高 ¥450,000,000 を維持することを取締役会条件とします。",
                ],
                "table": [
                    ["項目", "目標値", "管理区分"],
                    ["戦略コードネーム", "プロジェクト隼（ハヤブサ）", "EXEC ONLY"],
                    ["Outerwear & Coats ベンダーリベート目標", "7.8%", "Q3契約締結予定"],
                    ["最低現預金残高ライン", "¥450,000,000", "CFO承認必須"],
                ],
            }
        ],
    )

    # 7. JA DOCX: Ops Q4 2025 Return Postmortem
    _build_docx(
        ja_dir / "ops_q4_2025_return_postmortem.docx",
        title="2025年第4四半期 返品率上昇インシデント振り返り（Postmortem）",
        sections=[
            {
                "heading": "1. 事象と根本原因",
                "paragraphs": [
                    "2025年11月中旬、Jeansカテゴリ対象SKU（JN-2025-881）で染色ロット不良による洗濯後縮みおよびTokyo-East物流拠点でのサイズラベル誤貼付が発生しました。",
                    "結果として対象期間の週間返品率が通常11.2%から一時19.8%まで悪化しました。",
                ],
            },
            {
                "heading": "2. 週次返品率推移テーブル",
                "table": [
                    ["期間", "対象SKU", "返品率", "主な原因", "対応状況"],
                    ["2025-W45（発生前）", "JN-2025-881", "11.2%", "通常水準", "ベースライン"],
                    ["2025-W47（ピーク）", "JN-2025-881", "19.8%", "染色ロット縮み・ラベル誤貼付", "出荷一時停止実施"],
                    ["2025-W50（収束後）", "JN-2025-881", "10.4%", "再検品完了ロットへ切替", "クローズ済み"],
                ],
            },
        ],
    )

    # 8. EN DOCX: Ops Fulfillment SOP 2025 (ops + exec ONLY)
    _build_docx(
        en_dir / "ops_fulfillment_sop_2025.docx",
        title="Operations Fulfillment & Anomaly Escalation SOP (2025)",
        sections=[
            {
                "heading": "1. Real-Time Return-Rate Alert Response Tiers",
                "paragraphs": [
                    "This SOP is restricted to ops and exec roles. Duty managers must monitor Flink 15-minute sliding window alerts continuously."
                ],
                "table": [
                    ["Severity", "Trigger Condition", "Response SLA", "Required Action"],
                    ["WARNING", "return_rate > 20% in 15m window", "4 hours", "Inspect SKU defect logs and courier tickets"],
                    ["CRITICAL", "return_rate > 25% AND orders >= 20 in 15m window", "15-minute pager escalation", "Page Duty Manager and trigger automatic SKU batch hold"],
                ],
            }
        ],
    )

    # 9. JA PPTX: Promotion Calendar 2026
    _build_pptx(
        ja_dir / "promotion_calendar_2026.pptx",
        title="2026年 ECプロモーション・セール計画",
        slides_spec=[
            {
                "title": "年間主要プロモーション一覧",
                "bullets": [
                    "各施策はGMV拡大を目標としつつ、返品率の悪化を15%未満に抑える。",
                    "大型セール期間中は物流拠点の出荷バッファを確保する。",
                ],
                "table": [
                    ["イベント名", "期間", "対象カテゴリ", "割引率", "期待効果 / 備考"],
                    ["新春初売りセール", "2026-01-01 〜 01-07", "Sweaters / Outerwear", "20% OFF", "在庫消化と新規獲得"],
                    ["ゴールデンウィーク特別企画", "2026-04-29 〜 05-06", "Swim / Shorts", "15% OFF", "初夏需要の前倒し獲得"],
                    ["ブラックフライデー", "2026-11-27 〜 11-30", "全カテゴリ (Sitewide)", "30% OFF", "GMV +28%見込・72h出荷バッファ"],
                ],
            }
        ],
    )

    # 10. EN PPTX: Q1 2026 Category Review (analyst + exec)
    _build_pptx(
        en_dir / "q1_2026_category_review.pptx",
        title="Q1 2026 Category & Acquisition Channel Review",
        slides_spec=[
            {
                "title": "Channel CAC Targets & Mix",
                "bullets": [
                    "Search remains the largest acquisition channel with strict CAC discipline.",
                    "Email and Organic drive the highest repeat-order net revenue efficiency.",
                ],
                "table": [
                    ["Traffic Source", "Target CAC (USD)", "Primary Role", "Q1 Status"],
                    ["Search", "$14.20", "Volume acquisition", "On Track"],
                    ["Organic", "$3.80", "Brand & SEO traffic", "Outperforming"],
                    ["Facebook", "$22.50", "Prospecting campaigns", "Monitoring"],
                    ["Email", "$5.10", "Retention & repeat", "On Track"],
                    ["Display", "$26.00", "Upper-funnel awareness", "Cap spend"],
                ],
            }
        ],
    )

    # 11. JA Markdown: KPI Definitions
    (ja_dir / "kpi_definitions_ja.md").write_text(
        """# 共通KPI定義書（日本語版 / MetricFlow準拠）

## 1. 主要経営指標
| 指標名 | 論理名 | 計算式 | 説明 |
| :--- | :--- | :--- | :--- |
| `gmv` | 総取引額 (GMV) | `SUM(gross_revenue)` | キャンセル除外後の販売総額（USD） |
| `net_revenue` | 純売上 | `SUM(net_revenue)` | キャンセルおよび返品を除外した純売上（USD） |
| `return_rate` | 返品率 | `returned_item_count / non_cancelled_item_count` | 非キャンセル明細に対する返品明細の割合 |
| `cancellation_rate` | キャンセル率 | `cancelled_item_count / total_item_count` | 全明細に対するキャンセル明細の割合 |
| `average_order_value` | 平均注文単価 (AOV) | `gmv / order_count` | ユニーク注文件数あたりのGMV |

## 2. 日英表記揺れ・長音同義語ガイド
検索品質向上のため、カタカナ外来語の長音揺れはSudachiPyおよびNFKC正規化で吸収します。
- `ユーザ` / `ユーザー` -> `user`
- `カテゴリ` / `カテゴリー` -> `product_category`
- `ポリシー` / `ポリシ` -> `policy`
""",
        encoding="utf-8",
    )

    # 12. EN Markdown: KPI Change History
    (en_dir / "kpi_change_history.md").write_text(
        """# KPI Governance & Metric Revision History (EN)

## Revision Log
| Effective Date | Metric | Change Summary | Impact |
| :--- | :--- | :--- | :--- |
| 2024-07-01 | `return_rate` | Standardized denominator to `non_cancelled_item_count` (excluding cancelled items). | Comparable across all marts and Power BI. |
| 2025-01-01 | `mart_order_items` | Unified historical batch data with real-time Kafka/Flink streaming events (`data_source`). | Freshness improved from T+1 to near real-time. |
| 2025-09-01 | `average_order_value` | Promoted to core certified ratio metric (`gmv / order_count`). | Single source of truth in MetricFlow. |

## Governance Policy
All production dashboards and AI Analytics Agents must consume certified dbt marts or MetricFlow definitions only.
""",
        encoding="utf-8",
    )

    metadata: dict[str, dict[str, Any]] = {
        "en/logistics_sla_2025.pdf": {
            "lang": "en",
            "doc_type": "pdf_manual",
            "acl_roles": ["ops", "analyst", "exec"],
            "effective_date": "2025-01-01",
            "title": "Global Fulfillment & Logistics SLA Manual (2025)",
        },
        "ja/womens_sizing_change_2026.pdf": {
            "lang": "ja",
            "doc_type": "policy",
            "acl_roles": ["ops", "analyst", "exec"],
            "effective_date": "2026-10-01",
            "title": "レディース商品サイズ表改定通知（2026年秋冬EUスリムフィット）",
        },
        "ja/return_policy_2025.pdf": {
            "lang": "ja",
            "doc_type": "policy",
            "acl_roles": ["analyst", "ops", "exec"],
            "effective_date": "2025-01-01",
            "title": "返品・返金ポリシー規程（2025年版）",
        },
        "en/global_pricing_handbook_2025.pdf": {
            "lang": "en",
            "doc_type": "pdf_manual",
            "acl_roles": ["analyst", "exec"],
            "effective_date": "2025-02-01",
            "title": "Global Pricing & Gross Margin Handbook (2025)",
        },
        "en/exec_board_compensation_and_ma_2026.pdf": {
            "lang": "en",
            "doc_type": "confidential_brief",
            "acl_roles": ["exec"],
            "effective_date": "2026-01-15",
            "title": "CONFIDENTIAL: Board M&A Briefing & Executive Incentives (2026)",
        },
        "ja/exec_fy2026_margin_strategy_confidential.docx": {
            "lang": "ja",
            "doc_type": "confidential_brief",
            "acl_roles": ["exec"],
            "effective_date": "2026-02-01",
            "title": "【極秘・役員限定】FY2026 粗利改善・リベート戦略メモ",
        },
        "ja/ops_q4_2025_return_postmortem.docx": {
            "lang": "ja",
            "doc_type": "postmortem",
            "acl_roles": ["ops", "analyst", "exec"],
            "effective_date": "2025-12-20",
            "title": "2025年第4四半期 返品率上昇インシデント振り返り",
        },
        "en/ops_fulfillment_sop_2025.docx": {
            "lang": "en",
            "doc_type": "sop",
            "acl_roles": ["ops", "exec"],
            "effective_date": "2025-03-01",
            "title": "Operations Fulfillment & Anomaly Escalation SOP (2025)",
        },
        "ja/promotion_calendar_2026.pptx": {
            "lang": "ja",
            "doc_type": "promo_deck",
            "acl_roles": ["analyst", "ops", "exec"],
            "effective_date": "2026-01-01",
            "title": "2026年 ECプロモーション・セール計画",
        },
        "en/q1_2026_category_review.pptx": {
            "lang": "en",
            "doc_type": "review_deck",
            "acl_roles": ["analyst", "exec"],
            "effective_date": "2026-04-01",
            "title": "Q1 2026 Category & Acquisition Channel Review",
        },
        "ja/kpi_definitions_ja.md": {
            "lang": "ja",
            "doc_type": "kpi_spec",
            "acl_roles": ["analyst", "ops", "exec"],
            "effective_date": "2025-09-01",
            "title": "共通KPI定義書（日本語版 / MetricFlow準拠）",
        },
        "en/kpi_change_history.md": {
            "lang": "en",
            "doc_type": "kpi_spec",
            "acl_roles": ["analyst", "ops", "exec"],
            "effective_date": "2025-09-01",
            "title": "KPI Governance & Metric Revision History (EN)",
        },
    }

    meta_path = base_dir / "assets_metadata.yaml"
    meta_path.write_text(yaml.safe_dump(metadata, allow_unicode=True, sort_keys=True), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    meta = generate_all_assets()
    print(f"Generated {len(meta)} multi-format JA/EN documents under {ASSETS_DIR}")
