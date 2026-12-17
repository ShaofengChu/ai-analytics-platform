-- Singular business contract test:
-- Return rate and cancellation rate must stay within [0, 1] and net_revenue_usd <= gmv_usd.
select
    kpi_grain_key,
    metric_date,
    product_category,
    return_rate,
    cancellation_rate,
    gmv_usd,
    net_revenue_usd
from {{ ref('mart_daily_category_kpis') }}
where return_rate < 0
   or return_rate > 1
   or cancellation_rate < 0
   or cancellation_rate > 1
   or net_revenue_usd > gmv_usd
