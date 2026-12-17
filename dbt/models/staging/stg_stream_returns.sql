select
    cast(event_id as string) as event_id,
    cast(event_time as timestamp) as event_time,
    cast(order_item_id as int64) as order_item_id,
    cast(order_id as int64) as order_id,
    cast(user_id as int64) as user_id,
    cast(product_id as int64) as product_id,
    coalesce(nullif(trim(cast(product_category as string)), ''), 'Unknown') as product_category,
    coalesce(nullif(trim(cast(sku_id as string)), ''), 'Unknown') as sku_id,
    coalesce(nullif(trim(cast(distribution_center as string)), ''), 'Unknown') as distribution_center,
    coalesce(nullif(trim(cast(return_reason as string)), ''), 'Unknown') as return_reason,
    cast(round(cast(refund_amount_usd as numeric), 2) as numeric) as refund_amount_usd,
    cast(ingested_at as timestamp) as ingested_at
from {{ source('raw_stream', 'raw_stream_returns') }}
where order_item_id is not null
qualify row_number() over (
    partition by order_item_id
    order by event_time desc, ingested_at desc
) = 1
