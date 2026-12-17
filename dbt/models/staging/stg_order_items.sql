with batch_items as (
    select
        cast(id as int64) as order_item_id,
        cast(order_id as int64) as order_id,
        cast(user_id as int64) as user_id,
        cast(product_id as int64) as product_id,
        cast(inventory_item_id as int64) as inventory_item_id,
        coalesce(nullif(trim(cast(status as string)), ''), 'Unknown') as order_status,
        cast(round(cast(sale_price as numeric), 2) as numeric) as sale_price,
        cast(created_at as timestamp) as created_at,
        cast(created_at as date) as created_date,
        cast(shipped_at as timestamp) as shipped_at,
        cast(delivered_at as timestamp) as delivered_at,
        cast(returned_at as timestamp) as returned_at,
        'batch' as data_source,
        1 as source_priority,
        coalesce(
            cast(returned_at as timestamp),
            cast(delivered_at as timestamp),
            cast(shipped_at as timestamp),
            cast(created_at as timestamp)
        ) as event_ts
    from {{ source('thelook_ecommerce', 'order_items') }}
    where id is not null
),

stream_items as (
    select
        coalesce(o.order_item_id, r.order_item_id) as order_item_id,
        coalesce(o.order_id, r.order_id, 0) as order_id,
        coalesce(o.user_id, r.user_id, 0) as user_id,
        coalesce(o.product_id, r.product_id, 0) as product_id,
        o.inventory_item_id as inventory_item_id,
        case
            when r.order_item_id is not null then 'Returned'
            else coalesce(o.order_status, 'Processing')
        end as order_status,
        coalesce(o.sale_price, r.refund_amount_usd, cast(0 as numeric)) as sale_price,
        coalesce(o.event_time, r.event_time) as created_at,
        cast(coalesce(o.event_time, r.event_time) as date) as created_date,
        cast(null as timestamp) as shipped_at,
        cast(null as timestamp) as delivered_at,
        r.event_time as returned_at,
        'stream' as data_source,
        2 as source_priority,
        coalesce(r.event_time, o.event_time) as event_ts
    from {{ ref('stg_stream_orders') }} as o
    full outer join {{ ref('stg_stream_returns') }} as r
        on o.order_item_id = r.order_item_id
),

unified as (
    select * from batch_items
    union all
    select * from stream_items
)

select
    order_item_id,
    order_id,
    user_id,
    product_id,
    inventory_item_id,
    order_status,
    sale_price,
    created_at,
    created_date,
    shipped_at,
    delivered_at,
    returned_at,
    data_source
from unified
qualify row_number() over (
    partition by order_item_id
    order by source_priority desc, event_ts desc
) = 1
