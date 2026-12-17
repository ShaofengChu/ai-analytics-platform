-- Singular business contract test:
-- Net revenue must equal gross_revenue - return_amount and all revenue components must be non-negative.
select
    order_item_id,
    order_status,
    sale_price,
    gross_revenue,
    return_amount,
    net_revenue
from {{ ref('mart_order_items') }}
where net_revenue != (gross_revenue - return_amount)
   or net_revenue < 0
   or gross_revenue < 0
   or return_amount < 0
   or sale_price < 0
