# 共通KPI定義書（日本語版 / MetricFlow準拠）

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
