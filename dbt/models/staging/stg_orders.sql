with batch_orders as (
    select
        cast(order_id as int64) as order_id,
        cast(user_id as int64) as user_id,
        coalesce(nullif(trim(cast(status as string)), ''), 'Unknown') as order_status,
        coalesce(nullif(trim(cast(gender as string)), ''), 'Unknown') as customer_gender,
        cast(num_of_item as int64) as num_of_items,
        cast(created_at as timestamp) as created_at,
        cast(created_at as date) as created_date,
        cast(shipped_at as timestamp) as shipped_at,
        cast(delivered_at as timestamp) as delivered_at,
        cast(returned_at as timestamp) as returned_at,
        1 as source_priority
    from {{ source('thelook_ecommerce', 'orders') }}
    where order_id is not null
),

stream_orders as (
    select
        o.order_id,
        any_value(o.user_id) as user_id,
        case
            when countif(r.order_item_id is not null) > 0 then 'Returned'
            else any_value(o.order_status)
        end as order_status,
        'Unknown' as customer_gender,
        cast(count(distinct o.order_item_id) as int64) as num_of_items,
        min(o.event_time) as created_at,
        cast(min(o.event_time) as date) as created_date,
        cast(null as timestamp) as shipped_at,
        cast(null as timestamp) as delivered_at,
        max(r.event_time) as returned_at,
        2 as source_priority
    from {{ ref('stg_stream_orders') }} as o
    left join {{ ref('stg_stream_returns') }} as r
        on o.order_item_id = r.order_item_id
    where o.order_id is not null
    group by o.order_id
),

unified as (
    select * from batch_orders
    union all
    select * from stream_orders
)

select
    order_id,
    user_id,
    order_status,
    customer_gender,
    num_of_items,
    created_at,
    created_date,
    shipped_at,
    delivered_at,
    returned_at
from unified
qualify row_number() over (
    partition by order_id
    order by source_priority desc, created_at desc
) = 1
