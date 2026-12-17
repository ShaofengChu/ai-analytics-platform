{{
    config(
        materialized='table',
        partition_by={
            'field': 'metric_date',
            'data_type': 'date',
            'granularity': 'day'
        },
        cluster_by=['product_category', 'product_department']
    )
}}

select
    concat(
        cast(created_date as string),
        '|',
        product_category,
        '|',
        product_department,
        '|',
        user_country
    ) as kpi_grain_key,
    created_date as metric_date,
    product_category,
    product_department,
    user_country,
    cast(count(distinct order_id) as int64) as order_count,
    cast(count(*) as int64) as item_count,
    cast(countif(not is_cancelled) as int64) as non_cancelled_item_count,
    cast(countif(is_returned) as int64) as returned_item_count,
    cast(countif(is_cancelled) as int64) as cancelled_item_count,
    cast(sum(gross_revenue) as numeric) as gmv_usd,
    cast(sum(net_revenue) as numeric) as net_revenue_usd,
    cast(sum(return_amount) as numeric) as return_amount_usd,
    cast(sum(cogs) as numeric) as cogs_usd,
    cast(sum(gross_margin) as numeric) as gross_margin_usd,
    coalesce(
        safe_divide(
            cast(countif(is_returned) as float64),
            cast(countif(not is_cancelled) as float64)
        ),
        0.0
    ) as return_rate,
    coalesce(
        safe_divide(
            cast(countif(is_cancelled) as float64),
            cast(count(*) as float64)
        ),
        0.0
    ) as cancellation_rate
from {{ ref('mart_order_items') }}
group by
    created_date,
    product_category,
    product_department,
    user_country
